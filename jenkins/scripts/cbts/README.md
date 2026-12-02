<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CBTS — Change-Based Testing Selection

CI test-selection tool. Narrows the Jenkins stages and per-stage tests that
run, based on what the PR changed. New rules are added in Python only.

---

## Groovy CPS regression test

Run the stage-sharding regression from the repository root with Java and a
test-only classpath containing `groovy-all:2.4.21`, `groovy-cps:1.31`, and
`guava:11.0.1` (Maven groups `org.codehaus.groovy`, `com.cloudbees`, and
`com.google.guava`, respectively):

```bash
java -cp '/path/to/test-jars/*' groovy.ui.GroovyMain \
    jenkins/scripts/cbts/tests/test_stage_sharding.groovy
```

The test extracts the production CBTS stage functions and runs them through
`CpsTransformer` and `Continuable`, including numeric shard ordering, split
resizing, scope preservation, explicit selectors, and fallback. Ordinary Groovy
execution does not reproduce CPS closure/sort failures. Pass an optional path to
an older `L0_Test.groovy` to verify that the same test fails before the fix.

## Selection tiers

| Tier | Where | Basis |
|---|---|---|
| **1. Rules** | `cbts/rules/` | Path patterns and diffs. Each rule claims the files it understands and narrows to the blocks they affect. |
| **2. Coverage** | `cbts/coverage/selection/`, `cbts/coverage/tier.py` | Runs only on what Tier 1 left unclaimed (the *residual*), and only when every residual file is Python with test-attributed records in the touch DB, subject to AST checks for shared pytest state, or, with `--native-mode enabled` or `--native-mode enhanced`, a `cpp/` file whose changes map to Python-visible bindings. Maps changed lines to qualnames (C++: to torch ops / torch classes / nanobind names and their Python call sites) and removes entries no changed code reaches. Declines to the full run otherwise. See `cbts/coverage/selection/SELECTION.md` (§10 for C++). |

The touch DB is produced by the post-merge collection under
`cbts/coverage/collection/`; see `cbts/coverage/collection/COLLECTION.md`
for what it does and does not record.

Tier 2 is evaluated for every eligible CBTS run (`/bot run` and
`/bot run --post-merge`). Coverage decisions for authors outside
`CBTS_COVERAGE_PILOT_USERS` are shadow-only: their candidate scope, stages,
case counts, and skip rate are reported, and the baseline filter chain remains
active. The candidate decision and narrowed test DB are saved as an artifact.
Tier 1 decisions continue to apply to all users.

## Consumption layers

CBTS narrows test cases only; Build always runs.

| Layer | Where | Action |
|---|---|---|
| **2. Stage** | `L0_Test.groovy::launchTestJobs` | Intersect the baseline-eligible stage set with affected stages, then add PackageSanityCheck (kept iff `sanity_required`) and PerfSanity (kept iff `perfsanity_required`). Empty affectedSet + nothing force-kept → no-op. |
| **2.5. Split-resize** | `L0_Test.groovy::launchTestJobs` (`cbtsResizeSplits`) | Keep only shards `1..k` per narrowed stage, where `k` (duration-sized to ~2h/shard) is `affected_stage_split_counts`. |
| **3. Within-stage tests** | `L0_Test.groovy::renderTestDB` | Point trt-test-db at the narrowed `cbts_test_db/`. Each affected block's `tests:` is restricted to entries in the filter prefix subtree; unaffected blocks are dropped. |

CBTS only subtracts; anything it can't narrow → fallback to the existing
filter chain.

## Rules

Nine rules, registered in `cbts/command/main.py::RULE_CLASSES`:

| Rule | Scope | Files |
|---|---|---|
| `WaivesRule` | `waiveonly` | `tests/integration/test_lists/waives.txt` |
| `TestsDefRule` | `testdefonly` | `tests/**/*` (.py via AST; data files via dir walk-up) |
| `TestListRule` | `testlistonly` | `tests/integration/test_lists/test-db/*.yml` |
| `VisualGenRule` | `visualgenonly` | VG source and the exact VG serve schema; public VG/media changes also keep full CPU and shared serving tests, package sanity, and performance sanity; missing required validation forces fallback |
| `SpecDecRule` | `specdeconly` | `tensorrt_llm/_torch/speculative/**`, `tensorrt_llm/models/{eagle,medusa,redrafter}/**`, `examples/{eagle,medusa,redrafter,draft_target_model,ngram}/**`, `examples/llm-api/llm_speculative_decoding.py` (excl. docs; other suffixes incl. images kept as potential test fixtures) |
| `ModelingV2Rule` | `modelingv2only` | `tensorrt_llm/_torch/modeling_v2/**`, `cpp/tensorrt_llm/modeling_v2/**`, `cpp/cmake/modules/modeling_v2.cmake` (excl. docs); per target or family for changes under `models/` and `catalog/<category>/`, from paths and imports |
| `AgentFlowRule` | `agentflowonly` | `agent-flow/**` (excl. docs and out-of-scope metadata) |
| `OpenEngineRule` | `openengineonly` | `tensorrt_llm/grpc/openengine/**` (excl. docs) |
| `DocsRule` | `docsonly` | Outside noop paths: `docs/**` and verified Python docstring edits → `CPU-Build_Docs` plus registered documentation-related CPU tests; other `**/*.md` / `**/*.rst` → `CPU-Build_Docs` only |
| `OutOfScopeRule` | `noop` | Reviewed metadata paths, root issue-template, developer-assistant, and agent-skill (`skills/`) folders, `.gitignore` at any depth, conventional clang filenames under `cpp/`, verified static-check-only `pyproject.toml` edits, QA/dev lists, timing caches, microbenchmarks, and CBTS infrastructure; see `cbts/rules/README.md` |

See `cbts/rules/README.md` for per-rule logic.

## Scopes

| Scope | Meaning |
|---|---|
| `waiveonly` | `WaivesRule` fired solo: PR only edits `waives.txt`. |
| `testdefonly` | `TestsDefRule` fired solo: PR only edits files under `tests/**/*`. |
| `testlistonly` | `TestListRule` fired solo: PR only adds entries under `tests/integration/test_lists/test-db/*.yml`. |
| `visualgenonly` | `VisualGenRule` fired solo. Internal VG changes select VG test entries; schema changes also retain schema validation. Public VG/media changes additionally retain the complete CPU suite, shared serving integration tests, package sanity, and performance sanity. Missing required validation forces `null` fallback. |
| `specdeconly` | `SpecDecRule` fired solo: PR only touches speculative-decoding source paths (`tensorrt_llm/_torch/speculative/**`, `tensorrt_llm/models/{eagle,medusa,redrafter}/**`, `examples/{eagle,medusa,redrafter,draft_target_model,ngram}/**`, `examples/llm-api/llm_speculative_decoding.py`; excl. docs). Narrows to blocks containing spec-dec test entries (eagle / medusa / redrafter / ngram / draft-target-model / MTP). |
| `modelingv2only` | `ModelingV2Rule` fired solo: PR only touches modeling_v2 code -- the subtree (`tensorrt_llm/_torch/modeling_v2/**`, each family's native code in its `csrc/` included: one torch-op library per model family) or what the family libraries share (`cpp/tensorrt_llm/modeling_v2/**`, `cpp/cmake/modules/modeling_v2.cmake`); excl. docs, which are a fifth of the Python subtree — every catalog entry carries a contract document. A file in a target (`models/<family>/<target>/`, a directory the family's `routing.py` returns a target class from) selects that target's unit and accuracy tests; if `routing.py` cannot be read, the whole family counts as family code. Other Python code under `models/<family>/` or `catalog/<category>/` selects its own unit tests plus the tests of every target and every unit test file under `unittest/_torch/modeling_v2/` that imports it, read from the PR head (a deleted or moved module still counts through its importers); family code no target imports selects the whole family in place of its own unit tests, and family native or data files select the whole family. Explicit M3 family-source associations also retain named communication/MoE target tests across component directories, even when a mirror unit directory exists. Whole-tree checks and the shared FP4 test-helper CPU guard always run; shared code selects every modeling_v2 entry. No outward-facing fallback is needed: nothing beyond the resolver module is imported, and no family library is loaded, unless `LLM(modeling_v2=...)` is on; the CPU checks that keep this true run in every scope. The callers outside the subtree (`_torch/pyexecutor/model_loader.py`, `_torch/models/modeling_auto.py`) are left unclaimed, so touching them falls back to baseline. |
| `agentflowonly` | `AgentFlowRule` fired solo: PR only touches `agent-flow/**` source or test files (excl. docs). Runs `CPU-AgentFlow-UnitTest`. |
| `openengineonly` | `OpenEngineRule` fired solo: PR only touches `tensorrt_llm/grpc/openengine/**` source files (excl. docs). Narrows to the registered OpenEngine unit tests: the stub-based ones on matching `CPU-Generic-*` stages, plus `test_capability_conformance.py` on `A10-PyTorch-*`, which needs a GPU. |
| `docsonly` | `DocsRule` fired solo: all documentation changes run `CPU-Build_Docs`; changes under `docs/**` also run registered documentation-related CPU tests on matching `CPU-Generic-*` stages. Docs-only orchestration skips the SBSA track, so its resolved ARM stage is not launched. |
| `testsonly` | Multiple rules from the testsonly family fired (`waiveonly`, `testdefonly`, `testlistonly`, `visualgenonly`, `specdeconly`, `modelingv2only`, `agentflowonly`, `openengineonly`, `docsonly`); their narrows union. |
| `noop` | Rule(s) claimed files without contributing tests. No implicit CPU tests. CBTS infrastructure changes explicitly select CPU scripts tests with `testsonly` scope. |
| `null` (fallback) | A rule cannot decide, scopes don't combine, or there are unhandled files. Groovy defers to baseline filter chain. |

Actionable rules explicitly select their CPU stages and test entries; the entry
point does not append a generic CPU suite to their decisions.

`_combine_scopes` (`cbts/command/main.py`): rules with `scope="noop"` give way to any
actionable rule that also fired. Identical actionable scopes pass through;
testsonly-family mixes combine to `testsonly`; anything else returns
`None`.

A rule can yield `noop` (no impact), a narrow (actionable scope), or
`None` (cannot decide → fallback). Files matched by a rule are claimed;
unclaimed files in `pr.changed_files` → fallback.

Outside noop paths, Python docstring edits are a documentation contribution even in a mixed PR.
Input analysis verifies the raw patch against the checkout and parses both
source images. Literal docstring lines in existing scopes are removed from the
executable selection diff; the original patch is retained for reconstruction.
`DocsRule` claims a Python file only when no executable edits remain. Mixed
files continue through the other rules or coverage, and their selections union
with the docs build and CPU checks. This is a low-risk documentation policy,
not an exhaustive analysis of runtime `__doc__` readers.

## File map

```
jenkins/scripts/cbts/                  outer vendor dir — put on PYTHONPATH for `import cbts.*`
├── README.md              this file
├── cbts/                  the importable package
│   ├── __init__.py
│   ├── blocks.py          YAML index + path/waive lookup + filtered tmp test-db generation + per-stage count
│   ├── repository_reference.py  shared repository import and binding-reference index
│   ├── python_docstring_analysis.py  verified literal docstring edits → executable selection diff
│   ├── rules/
│   │   ├── README.md      per-rule logic
│   │   ├── base.py        Rule ABC + PRInputs + RuleResult
│   │   ├── _helpers.py    diff iteration + lookup-into-block_filters + stages_by_yaml_stem
│   │   ├── waives.py
│   │   ├── tests_def.py
│   │   ├── test_list.py
│   │   ├── visual_gen.py
│   │   ├── spec_dec.py
│   │   ├── modeling_v2.py
│   │   ├── modeling_v2_source.py  import and routing parser shared with the modeling_v2 CPU check
│   │   ├── agent_flow.py
│   │   ├── openengine.py
│   │   ├── docs.py
│   │   └── out_of_scope.py
│   ├── coverage/
│   │   ├── tier.py        Tier 2 entry: applies the selector to the test-db YAMLs, classifies every candidate entry
│   │   ├── selection/
│   │   │   ├── SELECTION.md  how a decision is made: qualname concepts, decline gates, narrowing
│   │   │   ├── selector.py   CoverageSelector.decide(): changed lines → qualnames → impacted / skippable per stage family
│   │   │   ├── native_selection.py  native modes, BorrowedCaptureDB, and NativeSelectionMixin: changed cpp/ files → bindings → call sites → cases
│   │   │   ├── python_change_analysis.py  shared AST scopes, bindings, and local dependencies
│   │   │   ├── python_receivers.py  Python AST reader (modules, calls, bindings, strings) and receiver types of `x.member` sites
│   │   │   ├── native_change_analysis.py  C++ path classes, structure parser, and diff decomposition
│   │   │   ├── native_scopes.py  C++ bracket matching and local declaration type index
│   │   │   ├── native_macros.py  #define / #include directives and macro call expansion
│   │   │   ├── native_paste.py  names a macro builds with `##`, and the macros that can produce a given name
│   │   │   ├── native_reference_index.py  reverse walk from changed C++ seeds to binding entries
│   │   │   ├── native_dead_code.py  whether an unreferenced C++ seed has any hidden external use
│   │   │   ├── native_boxes.py  1+N fallback boxes (entry fallbacks and test fallbacks)
│   │   │   ├── native_modeling_v2.py  the modeling V2 subtree: its owners and their scopes
│   │   │   ├── native_checkout.py  repository facade: tracked files, include graph, generators, JIT systems, and prebuilt artifacts
│   │   │   ├── native_build.py  post-merge build records reader
│   │   │   ├── native_build_writer.py  post-merge build record writer
│   │   │   ├── native_cmake.py  static CMake evaluator
│   │   │   ├── native_cmake_change.py  CMake diff no-op and directory box analysis
│   │   │   ├── native_generators.py  Python code-generator string words and written includes
│   │   │   ├── native_jit.py  C++ runtime-compiled kernel systems (XQA, trtllm-gen FMHA, DeepGEMM, fmha_v2)
│   │   │   ├── native_python_jit.py  Python runtime C++/CUDA compilation sites
│   │   │   ├── native_prebuilt.py  git runner with deadlines and Git LFS prebuilt imports manifest loader
│   │   │   ├── native_prebuilt_writer.py  prebuilt imports manifest and third-party root namespace writer
│   │   │   ├── native_bridge.py  Python call sites and test references of C++ binding entries
│   │   │   ├── native_listing.py  whether an op-listing call only reads registrations or executes ops
│   │   │   └── touch_db.py   read-only accessor over cbts_touchmap.sqlite + the untrusted-capture signals
│   │   └── collection/    post-merge collection that produces the touch DB (see its README / COLLECTION.md)
│   └── command/           unified CLI, `python -m cbts.command ...`
│       ├── main.py        `main` — CLI entry + Selector + SelectionResult + scope combine
│       ├── dryrun.py       `dryrun` — replay CBTS over historical commits → per-PR summary.txt + filtered YAMLs + INDEX.md (debug only)
│       ├── report_decision.py  `report-decision` — post the decision (hit-stage count, case-level skip rate, fallback) to OpenSearch for CI-health monitoring
│       ├── native_common.py  shared helpers for native CLI commands, inputs beside the DB, and per-file report formatting
│       └── coverage/
│           ├── pilot.py        `coverage pilot` — resolve the PR author for the coverage pilot policy
│           ├── selection/
│           │   ├── artifact.py `coverage selection artifact` — resolve and merge the x86/SBSA post-merge touch DBs and native inputs
│           │   ├── audit.py    `coverage selection audit` — report a touch DB's format, scale, untrusted rate and HEAD coverage gap
│           │   ├── explain.py  `coverage selection explain` — explain one commit's decision case by case (delegates to CoverageSelector)
│           │   ├── native_prebuilt_imports.py  `coverage selection native-prebuilt-imports` — write the prebuilt imports manifest
│           │   ├── native_build_record.py  `coverage selection native-build-record` — write a post-merge build record
│           │   └── native_explain.py  `coverage selection native-explain` — explain one commit's C++ changes; --audit
│           └── collection/
│               ├── pystart_report.py    `coverage collection pystart-report` — union leaf coverage DBs into the touch DB / report
│               └── compact_touch_db.py  `coverage collection compact-touch-db` — one-shot compact-schema sizing spike (dev only)
└── cbts_injectors/        bare-importable guest hooks (NOT part of the `cbts` package)
    ├── sitecustomize.py   loaded automatically by Python's `site` machinery in every instrumented subprocess
    └── cbts_plugin.py     pytest plugin, loaded via `-p cbts_plugin`
```

## Lookup algorithms

`YAMLIndex.find_match_for_waive` (waive ids): walks the pytest tree from
the waive id toward the root; the first level whose YAML has a matching
entry becomes the filter prefix for that block. Prefixes remember their
originating waive id(s) so `write_filtered_test_db` can apply the `-k`
keyword guard.

```
waive id (raw)
   ↓ normalize     strip SKIP/TIMEOUT/full:gpu/comments
   ↓ strip [params] if present
target_lookup     (function/class/file/dir level)
   ↓ try YAML at this level
       hit  → filter prefix = level (with originating waive ids)
       miss → strip one level up and retry
   ↓ all levels miss → recorded as miss; rule decides noop or partial-narrow
```

An entry matches a level when its canonical target (with `SKIP`/`TIMEOUT`/
`full:gpu`/`-k`/`-m`/`[params]` stripped) equals the level AND any `-k`
keyword filter on the entry contains an identifier from the waive id. `-m`
markers always pass (unverifiable from string).

The `-k` keyword guard runs twice: once at lookup, once when writing
`cbts_test_db/` (drops sibling entries whose `-k` doesn't match the waived
test).

`YAMLIndex.find_match_for_path` (testdef anchors): bidirectional pytest-
tree lineage. For an anchor `path::Class::method`, matches YAML entries
that share any common ancestor (sibling methods, sibling classes within
the same file, sibling files within the same dir). Files whose basename
doesn't start with `test_` (conftest.py, __init__.py, helper modules,
data files like `references/*.yaml` or `test_configs/*.yaml`) anchor on
their enclosing dir; if no YAML entry covers that dir, the lookup walks
up one directory at a time to the narrowest YAML-covered ancestor.

`YAMLIndex.git_path_to_yaml_key` (testdef path translation): maps a repo-
relative git path to its YAML namespace form by finding the first path
component that appears at the top of any YAML entry's canonical target.
Returns `None` for paths outside any YAML-referenced tree (top-level
integration conftest, helper modules in dirs no YAML mentions).

## When CBTS activates

CBTS activates for `/bot run` with any stage-selection or orthogonal flags.
The command first determines the eligible stage scope (`--stage-list`,
`--extra-stage`, GPU/backend filters, multi-GPU flags, and `--skip-test`).
CBTS then selects affected cases and stages within that scope. Sanity and
coverage-tier multi-GPU stages are retained only if they are in that scope.
Explicitly selected OnDemand and Post-Merge stages are eligible as well.

`--disable-cbts` remains the explicit kill switch. Official post-merge jobs
and infrastructure dry runs retain their existing bypasses. Coverage rollout
and auto-trigger retention policies remain in effect within the selected scope.

A null decision or selector failure runs the full command-selected scope.
Fallback never expands to stages outside that scope. Narrowed test-db artifact
failures likewise use the source test-db within the selected stages.

Stage patterns match original stage names even when narrowed stages have a
`-cbts` suffix. With `--stage-list` or `--extra-stage`, stages retain their
original shard IDs and split counts. Pytest collects and splits the full source
test list using the original durations, then intersects each shard with CBTS's
selected cases. A successful collection that removes every case from a nonempty
original shard is a successful no-op. The ordinary/agent runner records a skipped
CBTS control testcase so normal JUnit reporting still has a result; unexpected
empty collections and collection failures remain errors. Cases never move
from an unselected shard into a selected shard.

With `reuse_build`, the packaged pytest sources may predate the intersection
options. Before creating a companion, Jenkins checks option registration in the
packaged `tests/integration/defs/conftest.py` without importing it. If either
`--cbts-test-list` or `--cbts-shard-result` is unavailable, the selected stages
use the original source test list and original shard assignment. No companion
or new pytest options are passed in either ordinary/agent or native-sbatch runs.

## Stage scheduling

The Python selector returns affected candidates across pre-merge and Post-Merge
stages without filtering by trigger mode. Jenkins does not pass `post_merge` to
the selector. Groovy alone applies the command-selected stage scope, including
explicit `--stage-list` / `--extra-stage` requests and `--post-merge`.

The selector input has no `post_merge` field. VisualGen public API changes still
require runnable CPU and serving validation among the candidate stages. Dryrun
also reports all candidates; it has no `--post-merge` selector mode and does not
simulate downstream scheduling or shard intersections.

### Multi-GPU scope and approval

On bare `/bot run`, the normal pre-merge file-change rules and auto-trigger tags
first establish the eligible stage scope. CBTS narrows that scope; a Tier 1 hit
alone no longer adds a multi-GPU stage excluded by the baseline. This differs
from the old CBTS filter, which selected affected stages from the full inventory.
The `ci: full pre-merge approved` label authorizes multi-GPU dispatch; it does
not itself add stages to the scope. Dispatch also requires eligible multi-GPU
work and the normal single-GPU prerequisite checks.

Tier 2 only narrows single-GPU coverage. Its `enable_multi_gpu=true` means
“retain baseline multi-GPU work”, not that coverage proved a multi-GPU impact.
Coverage decisions retain all multi-GPU stages already in the command scope,
including Post-Merge PerfSanity stages selected by `--post-merge` or an explicit
stage flag. These run the original case lists without coverage narrowing.
Post-Merge multi-GPU stages are intentionally not excluded by the retention
clause. Auto-trigger retention in coverage mode also remains within the command
scope. Null decisions use the full command-selected baseline.

## How it's invoked (CI)

`getCbtsResult` calls `cbts.command main` twice on the L0_MergeRequest agent
(via `PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command main ...`):

1. `main --list-needed-diffs` → file patterns whose diffs Groovy must fetch
   (Ant-style globs).
2. `main cbts_input.json` → decision JSON on stdout. When any block was
   narrowed, writes `${LLM_ROOT}/cbts_test_db/` with the affected YAMLs and
   only their affected blocks (kept entries preserve `TIMEOUT (n)`,
   `ISOLATION`, `-k`, `-m` verbatim).

`CBTS_NATIVE_MODE` in `L0_MergeRequest.groovy` is passed to every `cbts.command main` call as
`--native-mode`: `"off"` (the default) lets a `cpp/` residual file decline Tier 2, and the
post-merge pipeline then makes neither the build records nor the prebuilt imports manifest;
`"enabled"` lets Tier 2 bound changed `cpp/` files soundly; `"enhanced"` adds unsound extensions
(`cbts/coverage/selection/SELECTION.md` §10.1). `main` rejects any other value, and CBTS falls
back to the command-selected stages. With either `"enabled"` or `"enhanced"`, each
`main cbts_input.json` run is bounded by `timeout 600`.

INPUT_JSON:

```json
{
  "changed_files": ["tests/..."],
  "diffs": {"tests/...": "@@ ..."}
}
```

Decision JSON:

```json
{
  "scope": "testsonly",
  "affected_stages": ["A10-PyTorch-1", "A10-PyTorch-2"],
  "reasons": [
    "[waives] waives.txt: +1 / -0 → 1 blocks, 2 stages",
    "[testdef] testdef: 1 path(s) → 1 blocks, 2 stages"
  ],
  "test_db_dir_override": "cbts_test_db",
  "affected_stage_test_counts": {"A10-PyTorch-1": 5, "A10-PyTorch-2": 5},
  "affected_stage_split_counts": {"A10-PyTorch-1": 1, "A10-PyTorch-2": 1},
  "sanity_required": false,
  "perfsanity_required": false
}
```

- `scope: null` → fallback; Groovy defers to baseline.
- `scope: "noop"` → rule(s) fired without a test contribution; the final
  affected stages remain empty. No generic CPU suite is appended. Layer 2
  still honors `sanity_required` / `perfsanity_required`.
- `test_db_dir_override: null` → no Layer 3 narrowing; trt-test-db reads
  the source test-db.
- `affected_stage_test_counts` → per-stage kept-entry count (telemetry).
- `affected_stage_split_counts` → per-stage duration-sized split count (Layer 2.5).

## Cross-job seed for stage agents

`cbts_test_db/` is written on the L0_MergeRequest agent and is not
available to downstream `L0_Test-*` pods. To deliver it per stage:

1. For an applied decision, `getCbtsResult` tars `cbts_test_db/` and uploads it to Artifactory,
   recording the path in `result.cbts_test_db_artifact_path` (rides along
   inside `testFilter`).
2. `renderTestDB` on the stage agent reads that tarball through the read
   helper (`jenkins/scripts/fetch_build_artifact.sh`) and extracts it
   into `${llmSrc}/${test_db_dir_override}`; trt-test-db then renders from
   the narrowed test-db.

If the upload, the read, or the extraction fails, the override directory is
absent and `renderTestDB` falls back to the source test-db. Layer 2 still
applies. For applied decisions, the tarball carries only the narrowed YAMLs,
so no PR diff text travels between jobs.

Shadow coverage decisions use the same `cbts/cbts_test_db.tar.gz` upload path,
then return `null` to the baseline filter chain. The archive contains the final
`cbts_shadow_decision.json` and, when present, the narrowed `cbts_test_db/`.
Downstream stages use the archive only when the CBTS result is applied, so
neither Layer 2 stage filtering nor Layer 3 test-db narrowing affects a shadow
run.
OpenSearch records the artifact path in `s_shadow_selection_artifact_path` after
a successful upload. `s_scope=coverage` with `b_cbts_applied=false` identifies
a successful shadow candidate.

## Split-resize heuristic (Layer 2.5)

`blocks.compute_stage_split_counts` sizes each narrowed stage to
`k = clamp(ceil(est_seconds / 2h), 1, stage.total_splits)` (cap parsed from
`L0_Test.groovy`). `est_seconds` sums the `.test_durations` cache over the
stage's kept entries (exact node-id, else subtree-sum, else average — over-counts
toward the cap, never under-sizes). Without explicit stage-list/extra-stage
selection, `filterCbtsStageJobs` keeps at most `k` shards per stage family;
pytest-split balances the narrowed list within them via `least_duration`.
Explicit stage selection instead preserves the original shard assignment and
applies `--cbts-test-list` after splitting. This applies to both ordinary and
sbatch execution.

`cbtsResizeSplits` also renames each narrowed stage with a `-cbts` suffix so its
narrowed result is never reused (whole-stage `REUSE_STAGE_LIST` or per-test
`reusePassedTestResults`) by a non-CBTS full run on the same commit. A suffix (not
a prefix) keeps the GPU type as the first `-` token, so positional stage-name
parsers need no change; full sanity / PerfSanity stages keep their original names
and reuse normally.

## Adding a new rule

1. **Create `cbts/rules/my_rule.py`** subclassing `Rule`:

   ```python
   from typing import Optional
   from cbts.blocks import YAMLIndex, Stage
   from .base import PRInputs, Rule, RuleResult

   class MyRule(Rule):
       name = "myrule"
       needs_diff_for = ("tests/**/*.py",)   # Ant globs; tuple per RUF012

       def __init__(self, yaml_index: YAMLIndex, stages: dict[str, Stage]):
           self.yaml_index = yaml_index
           self.stages = stages

       def apply(self, pr: PRInputs) -> Optional[RuleResult]:
           ...
           return RuleResult(
               handled_files={...},
               affected_stages={...},
               scope="myscope",          # or "noop"; None=fallback
               reason="why this fired",
               sanity_relevant=False,
               perfsanity_relevant=False,
               # Optional Layer 3 contribution: per-block prefix →
               # originating waive ids. Selector unions across rules.
               block_filters={
                   (yaml_stem, block_index): {
                       filter_prefix: {originating_waive_id, ...},
                   },
                   ...
               },
           )
   ```

2. Register in `cbts/command/main.py::RULE_CLASSES` (and adjust
   `build_rules()` if the constructor signature differs).

3. No Groovy edits needed.

4. If the new scope name should combine with existing testsonly-family
   scopes, add it to `_TESTSONLY_FAMILY` in `cbts/command/main.py`.

`Selector` unions `affected_stages` and `block_filters`; scopes are
combined via `_combine_scopes`.

## Fallback paths

CBTS defers to the existing filter chain when:

- PostMerge job
- `changed_files` is empty
- `cbts.command main` throws or stdout is unparsable
- Python returns `scope: null`
- A file in `pr.changed_files` is unhandled by every rule (e.g. a `.py`
  file outside any YAML namespace)
- A rule's `apply()` returns `RuleResult(scope=None, ...)` (rule fired
  but cannot decide; e.g. testdef blast-radius cap, testlist structural
  YAML edit)
- Combined scope is `None` (incompatible mix)
- Tier 2 declines on a `cpp/` residual file with `--native-mode off` (the default)
- Tier 2 declines on a `cpp/` residual file the native analysis cannot bound
  (unsupported path, unattributable change, unreachable or too-broad reverse walk,
  unbounded Python call site; see `cbts/coverage/selection/SELECTION.md` §10)
- Tier 2 declines: a residual edit reaches shared pytest state, a file is not Python, lacks test-attributed records in the
  touch DB, has an unbounded import-executed change (class body, signature,
  decorator, or unsupported module statement), has no usable patch, has
  unparsable source, or has a closure change with no wider row set. A small AST
  allowlist maps literal bindings, newly added builtin imports, and plain
  declarations to consumers/callers after a repository reference check (see
  `cbts/coverage/selection/SELECTION.md` §3-4).
- No touch DB artifact could be resolved — Tier 2 never runs
- The Tier-2 residual cannot be applied without conflicts to the selected coverage DB (the
  freshest complete build on a PR head's first run, then pinned for that head)
  revision (or the check cannot be completed) — Tier 1-owned file conflicts are ignored, while
  residual conflicts decline Tier 2 before download
- Layer 3 narrowing would empty a block — block keeps original tests
- `cbts_test_db` tarball upload or download/extraction fails — renderTestDB falls back to source
- Narrowed YAML missing/empty on a stage agent — renderTestDB falls back

Every fallback emits an `echo` log line.

## Keep-in-sync notes

`blocks.py::derive_mako_from_stage` mirrors Groovy
`getMakoArgsFromStageName` (~`L0_Test.groovy:2079`) and
`parseTaskConfigFromStageName` (~`:2066`). Update both when adding new
backends / orchestrators / stage-name conventions.
