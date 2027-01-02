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
Tier 2  coverage   Residual passes analysis and DB compatibility (Python, or C/C++/CUDA with --native-mode enabled) → scope=coverage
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
| A class body inside a function | the enclosing function | Changes to existing local class definitions require a full run. |
| **A signature or decorator line** | **the enclosing scope and the function** | The selector compares each declaration in both images. |
| A lambda or genexpr body | **the nearest enclosing named def** | `_collect_scopes` only discovers named `def`/`class` statements; changing a lambda in `def outer(): f = lambda: ...` lands on `outer` |

The DB cannot identify all consumers of a shared object.
A later test can read a cached attribute without executing the factory or a recorded method.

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
DB across the old and new include sets. A missing changed managed module requires a full run.
Tier 2 also keeps registered tests that directly import a changed managed module.
This includes imports before a test context exists. It does not trace arbitrary runtime imports or transitive dependencies.
Other Python changes still use symbol analysis. A vendor without any test-attributed row
across both sets causes a full run.

Python paths in `examples/`, `scripts/`, and other repository directories use the same
coverage and impact checks as `tensorrt_llm/`, including `conftest.py` and test helpers.

A file without attributed rows can contribute zero local runtime cases within the collection scope.
The selector checks the current [collector configuration](../collection/coveragerc.template).
In CI, the patch check reads the include patterns at the DB revision.
It compares the DB and PR trees with `git diff --find-renames -l0` in its temporary repository.
This disables the candidate limit for inexact rename detection.
It passes both results through `collection_paths` in `--coverage-db-meta`.
A missing map, an incomplete configuration, or an excluded historical path prevents selection for files without rows.
The CI checkout needs no additional history.

The decision records paths without rows in `zero_touch_files` and detected moves in `coverage_previous_paths`.
The selector retains previous whole-file hits and direct test imports of either path.
It also keeps direct test imports of files without rows, even without a detected move.
Low similarity can hide a rename. Dynamic imports and indirect collection dependencies can escape static analysis.
A function without rows in a partially covered file still uses the configured no-data policy.

A pytest session or collection hook can change the test inventory before a test context exists.
If an edit reaches a global hook, CBTS declines coverage selection.
Tier 2 keeps the full package sanity list for changes reaching shared fixtures, cached helpers, or persistent state. Unknown fixture scopes and unresolved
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

Tier 2 analyzes unclaimed package modules under `tensorrt_llm/`.
The package sanity policy excludes test support directories, conftest files, and modules that import pytest in either image.
A missing post-image or an unusable patch requires a full run. This includes deleted modules and missing rename sources.
An unbounded module statement or class definition requires a full run, even with an independent runtime change.
This includes an import that changes the module behind an alias when the selector cannot bound its consumers.
This protects GPU stages that package sanity and CPU tests cannot exercise.
Mixed edits can add fresh names from an existing import source, `typing`, or `collections.abc`.
These names must occur only in supported function annotations or trusted `TYPE_CHECKING` guards.
The previous module must neither bind nor reference these names.
Outside `typing` and `collections.abc`, the provider must define the class directly without a module `__getattr__`.
A shortened import can leave only unchanged names when the same function switches to a new helper.
If a repository module does not bind an added or removed name statically, CBTS requires a full run.
The import can load a submodule or invoke the provider's `__getattr__`.
When CBTS cannot compare all imports, deleted lines at a replacement must match the original import statement.
Changes to `__future__` imports require a full run.
Removing an import solely for registration or deleting a module call next to the import requires a full run.
Mixed edits can add new functions to a literal export list or add private fields with constant defaults and simple annotations.
They retain runtime hits and package sanity.

For mixed runtime and definition changes, Tier 2 can also verify these changes across the PR.

- Move unchanged classes and constants to a new module. The original module must re-export them with a matching literal `__all__`.
- Append fields with built-in annotations and constant defaults to an existing standard dataclass.
- Add the standard CuTe `set_name_prefix` call to a local kernel method. The class name and both profiler flags must match.

The selector records these files and their reasons in `expanded_import_files`.
It keeps whole-file hits for each source and its direct production importers.
It keeps tests that import those modules and follows helper imports and literal script names to their tests.
A script named `test_*.py` or `_test_*.py` can also have a launcher. The selector keeps both when registered.
It also keeps all CPU tests and package sanity.
Each source needs coverage from the file or a direct importer. A new module can use its original forwarding module.
Unknown import effects, global pytest hooks, and test helpers without a selectable test path still require a full run.

A cached function can become a wrapper that forwards cache methods to its local delegate.
The selector verifies the same standard `functools.cache` or `functools.lru_cache` decorator and a direct return call.
It accepts only matching `cache_clear`, `cache_info`, and `cache_parameters` assignments.
It follows helpers that import the wrapper module. For production importers, it keeps whole-file coverage and direct tests.

The selector compares every function declaration in both images, including repeated names.
Signature, decorator, and body changes retain runtime hits. Moving code between methods keeps tests for both methods.
For supported bindings, the selector combines import targets, local consumers, and registered unit and integration tests.
An unresolved production reference can add package sanity without discarding known hits.
If another production module imports a changed constant, this reference alone selects no GPU tests for the reader.
Without an independent hit, CBTS can skip every GPU test that exercises the reader.
Unregistered test references, test helpers, and conftest references to a changed binding require a full run.

For unresolved changes in ordinary `tests/test_common/` helpers, the selector keeps whole-file hits and follows static imports through other helpers.
It keeps importing tests and declines if an importer defines a global pytest hook.
This requires both source images and excludes pytest code, conftest files, and package initializers as changed helpers.

Changing or removing an existing function-local class definition requires a full run.
The same applies when the definition reads a changed binding. New local classes and docstring-only changes avoid this restriction.
Compile-time code outside the class definition, including method bodies, can record only the first compilation.
A cached factory can also record only the first call to a helper that its class body uses.
Later tests that reuse the cached class can lack rows for that helper.

Every coverage decision sets `sanity_required=True`.
Jenkins keeps all eligible PackageSanityCheck jobs, including jobs outside the static stage map.
Other rules and coverage cannot narrow their shared `l0_sanity_check.yml` list.
The analysis also declines if the binding is consumed by import-executed code. Otherwise its consumers
are resolved exactly like changed function bodies. If a consumer is new or absent from the DB, Tier 2
may walk direct, unshadowed local caller edges until every branch reaches a qualname with DB rows. An
unresolved branch, cycle, or use of the function as a value falls back to the configured no-data policy
(all touches in the same file by default, §5).
This is why `_LINUX_EBADHANDLE = 521` can be bounded through `_is_lock_infra_error` and its recorded
callers without treating all import-time execution as safe or assuming that `_` means private.

### 4.1 Closures

A named closure's body is recorded under its own qualname (`COLLECTION.md` §2.1), so both ways a
changed line reaches it resolve to the closure itself, not its enclosing def:

- **A direct line change inside the closure** resolves to that qualname through `qualnames_for_lines`
  and uses `tests_touching_func(f, q)` when it has rows. Otherwise `_uncovered_impact`
  tries a local-caller bound for eligible consumers and applies the configured no-data
  policy if no bound is available.
- **Binding-consumer resolution** — "does this def use a binding that just changed" — is a separate
  mechanism, `_FunctionNames` in `python_change_analysis.py`. `_recorded_definition_groups` records a
  nested def under its own qualname, so it gets its own fact there too; only a nested def's *signature*
  (decorators, defaults, annotations), which genuinely runs in the outer scope at definition time, rolls
  up into the outer def's own fact (`_include_signature_loads`) — its body, which only runs when the
  nested def itself is later called, gets its own independent `_FunctionNames` fact instead, same as
  any other qualname in `definition_groups`. A closure built by one test and invoked by a different one
  (a cached decorator, a session-scoped fixture) is why this distinction matters: resolving to the outer
  def would only find the constructing test, missing the one that actually depends on the binding.

One case remains conservative by construction: **a lambda or genexpr body** attributes to its nearest
enclosing *named* def, since `_collect_scopes` only discovers named `def`/`class` statements. A lambda or
genexpr can appear anywhere an expression can, nested inside each other and themselves to arbitrary depth,
so there is no static-analysis path to resolve a changed line to it directly; collection follows this by
dropping their frames too (`COLLECTION.md` §5.1). The enclosing def's rows stand in instead, but only
reflect when the enclosing def *itself* ran, not when the lambda inside it did, so the gap is the same
shape as the cached-closure case above: a lambda created by one test and invoked by another gives the
invoking test no rows on the enclosing def, and it can be missed.

## 5. Full impact resolution

Standalone coverage callers decline an unresolved import unless they opt in to package sanity.
The selector retains independent runtime hits in either case where selection succeeds.

```
for each residual file:
  ├ no attributed rows and outside collection → decline
  ├ no usable diff / unparsable → decline
  ├ diff has no lines           → contributes nothing (comment / blank only)
  └ for each changed qualname:
       ├ supported module binding/declaration
       │    ├ unresolved reference → package sanity if eligible, otherwise decline
       │    └ local consumers → rows / local caller bound / no-data fallback
       ├ unbounded module or class effect → decline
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
This preserves all eligible CPU stages, test blocks, and original splits.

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

---

## 10. Native C/C++/CUDA selection (`--native-mode enabled`, `file-v3`)

Tier 1 rules claim Modeling V2 families (`tensorrt_llm/_torch/modeling_v2/**`, both top-level and
target-level `csrc/` layouts). Tier 2 evaluates only unclaimed residual files:
non-Python residuals decline when `--native-mode off`, while `--native-mode enabled` audits C/C++/CUDA
residuals (`native_file_selector.py`) through the `file-v3` gates (legacy `file-v1`/`file-v2` databases are rejected) without static call-graph heuristics:

- **Post-Merge ground truth (`file-v3`)**: `L0_PostMerge` extracts CMake `codemodel-v2`, `ninja -t deps`
  preprocessor include cones, in-process `libzstd.so.1` `.cubin.tar.zst` archives, and parallel ELF
  `.o`/precompiled `.a`/`.so`/`.cubin` symbols + `<sym>#`/`<poly>#`/`<obj>#<shared>` hubs + dynamic
  `so_sym:` intersection + Tarjan SCC bitmasks + `_ZTI` virtual inheritance + `.init_array` direct/indirect
  (`.data*` / vtable) constructor reachability (`native_build_graph.py`, `native-build-graph-v3`),
  joins them with four-way runtime portal and CUDA kernel/graph probes (`native_runtime.py`,
  `cbts_cuda_hook.c`), and flattens them into the dedicated `native_touch(case_stage_id, target, kind)`
  table (`kind` in `'file'`, `'retention'`) in `cbts_touchmap.sqlite` (keeping `touch` / `touch_rows`
  strictly Python-only). Any CUDA hook table/symbol overflow records a stage-scoped `incomplete` taint
  (`native_cuda_hook_overflow`) so affected stages are never under-run.
- **Five fail-closed mechanical gates**:
  1. `native_untracked_or_build_file` / `native_no_diff`: files absent from `known_native_files`
     (`CMakeLists.txt`, `.cmake`, `requirements.txt`, `.a`/`.so`, newly added/deleted sources) or
     missing readable post-images / reconstructible diff hunks decline (and are rejected upfront in
     `coverage_preflight` before downloading artifacts);
  2. `native_include_topology_changed` / `native_preprocessor_changed` / `native_unparsable`: adding,
     removing, changing, repeating, reordering, or moving any `#include` or `#include_next` directive
     declines (there is no `TU ∪ Header` include-addition union); raw source through the last complete
     logical `#include` / `#include_next` must match byte-for-byte verbatim; any `#if*` / `#elif*` /
     `#else` / `#endif` conditional directive edit or conditional wrapping of unchanged functions declines;
     adding, removing, changing, reordering, or splitting/joining backslash continuations of any `#define`
     / `#undef` / `#line` directive (preserving both normalized tokens and physical line span so `__LINE__` never
     shifts), adding/removing/modifying any `#pragma` other than in-body `#pragma unroll`, or unbalanced/conditional-branch-mismatched
     brackets declines;
  3. `native_dlopen_initializer` / `native_binding_or_ctor_changed`: files with Post-Merge `.init_array` /
     `.fini_array` non-registration constructors/destructors decline (an unproved indirect jump/call in a
     shipped `.init_array`, `.ctors`, `.fini_array`, or `.dtors` startup slot or its transitive executed
     callees withholds the host graph fail-closed, whereas `PyInit_*` Python module-init roots remain
     separate), headers decline any edit outside unchanged non-ctor/dtor/`operator`/`constexpr`/`consteval`
     function bodies, and translation units decline any diff touching `TORCH_LIBRARY*` / `NB_MODULE` /
     `PYBIND11_MODULE` / `RegisterOperators`, `__attribute__` / non-standard `[[...]]` / `_Pragma(...)` /
     non-PTX `asm(...)`, `extern "C"` linkage wrappers, external-linkage host `inline`/template COMDAT
     functions, non-COMDAT `STB_WEAK` hook symbol overrides, unrecognized registration blocks, added or
     removed non-`constexpr` namespace-scope / in-class `static` definitions, top-level `enum` edits, or
     constructor/destructor/`operator` definitions;
  4. `native_db_drift_conflict`: checked upfront before any lookup;
     unverified (`None`) drift or any `db_commit..merge_base` changed path outside the strict harmless
     pure-documentation allowlist (`docs/**.{md,rst,txt}`, root `README.md` / `LICENSE*` — preserved
     with `git diff --no-renames --name-only -z` so rename sources are never hidden) declines;
  5. `native_zero_recorded_tests`: empty `db.native_tests_touching_file(path)` declines.
- **Physical outer black-box degradation & stage-family retention**:
  - Translation units and headers resolve directly to `db.native_tests_touching_file(path)` (scoped to
    verified stages and closed over `ninja -t deps` include cones and ELF `_ZTI` derived clusters), while any stage that recorded
    collection-time (`test == ''`) touches on the matched native files omits its stage family from
    `skippable` so dedicated and shared blocks stay intact;
  - Residual potentially in-repo `<native_portal>` misses merge into `impacted` per stage/test (or omit
    the stage family from `skippable` when recorded under `test == ''`);
  - Uninstrumented `*-CPP-*` GoogleTest stages remain outside `cov.skippable` and always run in full,
    `cpp/test_unit_tests.py` / `cpp/test_multi_gpu.py` wrapper entries and source-scanning tests are
    retained inside instrumented stages, and changes touching `CUDADriverWrapper` handle-resolved launch
    paths keep all native stage families in full unless `TouchDB` records `native_cuda_dlsym_hook=1`.
    Both sets come from `toolchain_probe` facts (recorded DB metadata when complete, falling back to a
    live probe of the checkout, plus a confined incremental scan of changed native residual files for
    newly introduced `CUDADriverWrapper` / `cuLaunchKernel*` / `cuGetProcAddress` calls):
    unit tests that read repository sources as data (`read_text` / `open` / `glob` / `iterdir` over
    `cpp/` or `csrc/` paths, such as the PEFT grouped-GEMM and GLM-5.3 Lamport layout checks) are
    retained for edits to the files they read, and `CUDADriverWrapper` / `cuLaunchKernel*` /
    `cuGetProcAddress` users plus the CMake subtrees they pull in form the driver-wrapper set. Without
    source-reading facts the coverage tier declines, and an empty driver-wrapper set counts every path.
- **Multi-architecture policy (CPU fusion-first + GPU independent-first with cautious fusion)**:
  - **CPU host architectures (`x86_64` + `SBSA/aarch64`)**: `pystart-report` fuses both canonical
    `NativeBuildGraph` artifacts into a unified spine (`known_files`,
    `dlopen_initializer_files`, `weak_hook_symbols`) while expanding each stage's `<native_portal>` hits through its own
    `<host_arch>@*` `.o` subgraph so `#ifdef __x86_64__` vs `#ifdef __aarch64__` headers stay faithful.
    Every stage family requires its host CPU architecture to be present in `native_host_archs` (an empty
    or missing host-arch list keeps all native stages in full).
  - **GPU SM architectures (`SM80`/`86`/`89`/`90`/`100`/`120`)**: each GPU stage family narrows
    independently from its own `native_touch` runtime rows (never borrowing `safe` skips across SM
    generations), with three cautious guards: (i) multi-SM fatbin `.cu` sources act as file-level boxes
    without guessing `#if __CUDA_ARCH__` branches; (ii) YAML blocks shared across multiple GPU stage
    families cautiously union `impacted` across all serving families; and (iii) every scheduled split of
    a stage family in `L0_Test.groovy` must independently appear in `native_covered_stages` before that
    family can prune native tests.
- **Declared lexical source-analysis boundaries**: Because Pre-Merge selection runs before PR C++/CUDA
  compilation (`--native-mode` defaults to `off`), `NativeFileSelector` performs bounded lexical/token
  checks rather than full C++ preprocessing, overload resolution, or ABI layout compilation. Edits that
  relocate declarations across unchanged `#pragma pack` or `#if 0` spans in `.cpp`/`.cu` files, alter
  overload resolution or base-class construction of unchanged static-lifetime definitions without
  touching header files, or define weak-hook symbols solely through macro aliases invisible in the changed
  translation unit are declared static boundaries outside lexical narrowing. Local `dryrun` / `explain`
  commands are offline diagnostic previews rather than production CI artifact gates.
