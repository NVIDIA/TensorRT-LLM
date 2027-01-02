<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CBTS — Change-Based Testing Selection

CI test-selection tool. Narrows the Jenkins stages and per-stage tests that
run, based on what the PR changed. New rules are added in Python only.

---

## Selection tiers

| Tier | Where | Basis |
|---|---|---|
| **1. Rules** | `cbts/rules/` | Path patterns and diffs. Each rule claims the files it understands and narrows to the blocks they affect. |
| **2. Coverage** | `cbts/coverage/selection/`, `cbts/coverage/tier.py` | Maps residual Python changes to tests using the touch DB (plus C/C++/CUDA `file-v3` residuals in `native_touch` when `--native-mode enabled`). Only Python files in the collection scope may contribute zero local cases when rows are absent. Coverage keeps package sanity and known hits. Global pytest hook changes require a full run. See `cbts/coverage/selection/SELECTION.md`. |

The touch DB is produced by the post-merge collection under
`cbts/coverage/collection/`; see `cbts/coverage/collection/COLLECTION.md`
for what it does and does not record.

Tier 1 applies to all PR authors on eligible CBTS runs (`/bot run` and
`/bot run --post-merge`). Tier 2 applies only to PRs targeting `main`.
An unknown target branch disables Tier 2. Coverage builds must record `branch=main` in `build_info.txt`.
Jenkins prepares and audits the touch DB for Tier-2
residuals, and successful coverage decisions narrow the actual test run.
If coverage is unavailable or cannot safely narrow the changes, CI keeps the
command-selected stages. `/bot run --disable-cbts` still disables CBTS.

Tier 2 automatically deduplicates GPU entries selected only by coverage.
Each group keeps at least 50% of its entries, rounded up.
The selector takes one entry per pytest function each round until it fills the quota. See
[GPU deduplication](cbts/coverage/selection/SELECTION.md#gpu-deduplication-of-tier-2-hits)
for the grouping and protection rules.

## Consumption layers

CBTS narrows test cases only; Build always runs.

| Layer | Where | Action |
|---|---|---|
| **2. Stage** | `L0_Test.groovy::launchTestJobs` | Intersect the command-selected stages with `affected_stages`, including affected PerfSanity stages. Also keep eligible PackageSanityCheck stages if `sanity_required`. The coverage tier can retain eligible multi-GPU and auto-triggered stages. |
| **2.5. Split-resize** | `L0_Test.groovy::launchTestJobs` (`cbtsResizeSplits`) | Keep only shards `1..k` per narrowed stage, where `k` (duration-sized to ~1h/shard) is `affected_stage_split_counts`. |
| **3. Within-stage tests** | `L0_Test.groovy::renderTestDB` | Point trt-test-db at the narrowed `cbts_test_db/`. Each affected block's `tests:` is restricted to entries in the filter prefix subtree; unaffected blocks are dropped. |

CBTS narrows the command-selected stage set. If it cannot make a selection, CI keeps that set.

## Rules

Rules registered in `cbts/command/main.py::RULE_CLASSES`:

| Rule | Scope | Files |
|---|---|---|
| `PythonFormattingRule` | `noop` | Python files whose patch is a verified pure reformat: identical complete ASTs (docstrings and type comments included) and unchanged comments |
| `WaivesRule` | `waiveonly` | `tests/integration/test_lists/waives.txt` |
| `VendorRule` | `noop` / `coverage` | Match lock and patch updates to managed sources. Use [whole-tree coverage](cbts/rules/README.md#vendorrule) when source edits alone cannot bound the update. |
| `TestsDefRule` | `testdefonly` | `tests/**/*` (.py via AST; data files via dir walk-up) |
| `TestListRule` | `testlistonly` | `tests/integration/test_lists/test-db/*.yml` |
| `VisualGenRule` | `visualgenonly` | VG source, including `tensorrt_llm/serve/api/visual_gen/**`, the exact VG serve schema, and the native build files VG shares with Modeling V2 (`cpp/cmake/modules/modeling_v2.cmake`, `cpp/tensorrt_llm/modeling_v2/common/familyLibrary.version`); public VG/media changes also keep full CPU and shared serving tests, package sanity, and performance sanity; missing required validation forces fallback |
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
| `visualgenonly` | `VisualGenRule` fired solo. Migrated VisualGen target changes select the mirrored target suite. Family and catalog changes include importing target suites, including VisualGen consumers of the LLM catalog and OpWrapper. Other internal VG changes, including the isolated HTTP serving package, select VG test entries; schema changes also retain schema validation. Public VG/media changes additionally retain the complete CPU suite, shared serving integration tests, package sanity, and performance sanity. Missing required validation forces `null` fallback. |
| `specdeconly` | `SpecDecRule` fired solo: PR only touches speculative-decoding source paths (`tensorrt_llm/_torch/speculative/**`, `tensorrt_llm/models/{eagle,medusa,redrafter}/**`, `examples/{eagle,medusa,redrafter,draft_target_model,ngram}/**`, `examples/llm-api/llm_speculative_decoding.py`; excl. docs). Narrows to blocks containing spec-dec test entries (eagle / medusa / redrafter / ngram / draft-target-model / MTP). |
| `modelingv2only` | `ModelingV2Rule` fired solo: PR only touches modeling_v2 code -- the subtree (`tensorrt_llm/_torch/modeling_v2/**`, each family's native code in its `csrc/` included: one torch-op library per model family) or what the family libraries share (`cpp/tensorrt_llm/modeling_v2/**`, `cpp/cmake/modules/modeling_v2.cmake`); excl. docs, which are a fifth of the Python subtree — every catalog entry carries a contract document. A file in a target (`models/<family>/<target>/`, a directory the family's `routing.py` returns a target class from) selects that target's unit and accuracy tests; if `routing.py` cannot be read, the whole family counts as family code. Other Python code under `models/<family>/` or `catalog/<category>/` selects its own unit tests plus the tests of every target and every unit test file under `unittest/_torch/modeling_v2/` that imports it, read from the PR head (a deleted or moved module still counts through its importers); family code no target imports selects the whole family in place of its own unit tests, and family native or data files select the whole family. Explicit M3 family-source associations also retain named communication/MoE target tests across component directories, even when a mirror unit directory exists. Whole-tree checks and the shared FP4 test-helper CPU guard always run; shared code selects every modeling_v2 entry. No outward-facing fallback is needed: nothing beyond the resolver module is imported, and no family library is loaded, unless `LLM(modeling_v2=...)` is on; the CPU checks that keep this true run in every scope. The callers outside the subtree (`_torch/pyexecutor/model_loader.py`, `_torch/models/modeling_auto.py`) are left unclaimed, so touching them falls back to baseline. |
| `agentflowonly` | `AgentFlowRule` fired solo: PR only touches `agent-flow/**` source or test files (excl. docs). Runs `CPU-AgentFlow-UnitTest`. |
| `openengineonly` | `OpenEngineRule` fired solo: PR only touches `tensorrt_llm/grpc/openengine/**` source files (excl. docs). Narrows to the registered OpenEngine unit tests: the stub-based ones on matching `CPU-Generic-*` stages, plus `test_capability_conformance.py` on `A10-PyTorch-*`, which needs a GPU. |
| `docsonly` | `DocsRule` fired solo: all documentation changes run `CPU-Build_Docs`; changes under `docs/**` also run registered documentation-related CPU tests on matching `CPU-Generic-*` stages. Docs-only orchestration skips the SBSA track, so its resolved ARM stage is not launched. |
| `testsonly` | Multiple rules from the testsonly family fired (`waiveonly`, `testdefonly`, `testlistonly`, `visualgenonly`, `specdeconly`, `modelingv2only`, `agentflowonly`, `openengineonly`, `docsonly`); their narrows union. |
| `noop` | Rule(s) claimed files without contributing tests. No implicit CPU tests. CBTS infrastructure changes explicitly select CPU scripts tests with `testsonly` scope. |
| `null` (fallback) | A rule cannot decide, scopes don't combine, or there are unhandled files. Groovy defers to baseline filter chain. |

Coverage selection keeps all eligible `l0_cpu` stages with their original splits.
Tier 1 rules select their own CPU tests. Tier 2 analyzes import effects and runtime changes together.
An unbounded module or class effect requires the baseline pipeline, even with a separate runtime edit.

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
│   │   ├── vendor.py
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
│   │   │   ├── native_file_selector.py  pre-merge mechanical gates + file-v3 TouchDB lookup for C/C++/CUDA files
│   │   │   ├── python_change_analysis.py  shared AST scopes, bindings, and local dependencies
│   │   │   └── touch_db.py   read-only accessor over cbts_touchmap.sqlite + the untrusted-capture signals
│   │   └── collection/    post-merge collection that produces the touch DB (see its README / COLLECTION.md)
│   └── command/           unified CLI, `python -m cbts.command ...`
│       ├── main.py        `main` — CLI entry + Selector + SelectionResult + scope combine
│       ├── prepare_input.py   `prepare-input` — compute merge-base, collect changed files/diffs, and stamp head_commit
│       ├── dryrun.py       `dryrun` — replay CBTS over historical commits → per-PR summary.txt + filtered YAMLs + INDEX.md (debug only)
│       ├── report_decision.py  `report-decision` — post the decision (hit-stage count, case-level skip rate, fallback) to OpenSearch for CI-health monitoring
│       └── coverage/
│           ├── selection/
│           │   ├── artifact.py `coverage selection artifact` — resolve and merge the x86/SBSA post-merge touch DBs
│           │   ├── audit.py    `coverage selection audit` — report a touch DB's format, scale, untrusted rate and HEAD coverage gap
│           │   └── explain.py  `coverage selection explain` — show impact before GPU deduplication (see coverage_dedup for removals)
│           └── collection/
│               ├── extract_inputs.py      `coverage collection extract-inputs` — stream-extract stage coverage archives and retry tags
│               ├── pystart_report.py      `coverage collection pystart-report` — union leaf coverage DBs into the touch DB / report
│               ├── native_build_graph.py  `coverage collection native-build-graph` — extract CMake, Ninja, and ELF native build graph
│               ├── toolchain_probe.py     `coverage collection toolchain-probe` — probe compiler/CUDA ABI and dynamic repo couplings
│               └── compact_touch_db.py    `coverage collection compact-touch-db` — one-shot compact-schema sizing spike (dev only)
└── cbts_injectors/        bare-importable guest hooks (NOT part of the `cbts` package)
    ├── sitecustomize.py   loaded automatically by Python's `site` machinery in every instrumented subprocess
    └── cbts_plugin.py     pytest plugin, loaded via `-p cbts_plugin`
```

## Lookup algorithms

`YAMLIndex.find_matches_for_waive` walks the pytest tree from the test ID
through its parents. For a waiver change, the first matching level in each
test-db context becomes the filter prefix for that context's matching blocks.
Test-list additions use the first matching level across the entire index.
An ID is recorded as a miss when no level matches.

The lookup strips annotations, pytest options, and parameter suffixes to
compare targets. The original test IDs are retained so the lookup and
`write_filtered_test_db` can apply the `--ignore` path and `-k` keyword
checks. `-m` markers depend on runtime metadata.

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
CBTS then selects affected cases and stages within that scope. Stages named
by `--extra-stage` run with the source test-db, their original stage names,
and their original shard assignments. Other stages in the scope still use
CBTS. Sanity and coverage-tier multi-GPU stages are retained only if they
are in that scope.
Explicitly selected OnDemand and Post-Merge stages are eligible as well.

`/bot run --disable-cbts` disables both tiers for one run.
To disable only Tier 2 for new runs, set `CBTS_DISABLE_COVERAGE_SELECTION=true`
in the Jenkins job environment. Jenkins skips coverage DB preparation.
Tier 1 and post-merge coverage collection remain active. Unset the variable
to restore normal Tier 2 selection.

Official post-merge jobs and infrastructure dry runs bypass CBTS selection. Auto-trigger
retention policies remain in effect within the selected scope.

A null decision or selector failure runs the full command-selected scope.
Fallback never expands to stages outside that scope. Narrowed test-db artifact
failures likewise use the source test-db within the selected stages.

Stage patterns match original stage names even when narrowed stages have a
`-cbts` suffix. With `--stage-list` or `--extra-stage`, stages retain their
original shard IDs and split counts. For stages still subject to CBTS, pytest
collects and splits the full source test list using the original durations,
then intersects each shard with CBTS's selected cases. A successful collection
that removes every case from a nonempty original shard is a successful no-op.
The ordinary/agent runner records a skipped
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

Tier 2 can narrow single-node, single-GPU and multi-GPU stages.
The normal scheduling gates still apply. CBTS keeps multi-node blocks and
blocks that serve an uninstrumented stage. If selection fails, the command
uses its baseline stage set.

## How it's invoked (CI)

`getCbtsResult` invokes `cbts.command` in two steps on the `L0_MergeRequest` agent
(via `PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command ...`):

1. `prepare-input --repo-root . --target-branch <branch> --pinned-head <sha> --pinned-base <sha> --changed-files-json cbts_changed_files.json --fallback-plan-out cbts_fallback_plan.json --out cbts_input.json` →
   computes `merge-base` and collects `changed_files` and needed diffs from local git when a 40-hex
   `--pinned-base` is supplied (or writes `cbts_fallback_plan.json` and exits `3` when `--pinned-base`
   is unpinned or missing locally so Groovy fetches authoritative API diffs and re-runs
   `prepare-input ... --fallback-diffs-json cbts_fallback_diffs.json`), stamping `head_commit` (and
   `base_commit` only when resolved against an explicit `--pinned-base` or standalone local invocation).
2. `main cbts_input.json` → decision JSON on stdout. When any block was
   narrowed, writes `${LLM_ROOT}/cbts_test_db/` with the affected YAMLs and
   only their affected blocks (kept entries preserve `TIMEOUT (n)`,
   `ISOLATION`, `-k`, `-m` verbatim).

3. For eligible residual files, Jenkins repeats the selection with
   `--coverage-db-meta` and the available `--coverage-db`. Tier 2 deduplicates
   eligible GPU entries when it writes the test DB. Tier 1 selections stay
   outside the groups and do not count toward the quota.

The console and the dry-run summary show `coverage_dedup`. Its `groups` list
identifies the representatives and the entries removed from the generated
YAMLs. Jenkins sends only the summary in `reasons` to downstream jobs.

INPUT_JSON:

```json
{
  "changed_files": ["tests/..."],
  "diffs": {"tests/...": "@@ ..."},
  "base_commit": "<40-hex-sha>",
  "head_commit": "<40-hex-sha>"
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
  still honors `sanity_required`.
- `perfsanity_required` → diagnostic signal retained in the decision JSON.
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

`cbtsResizeSplits` adds `-cbts` to each narrowed stage name.
The suffix separates whole-stage reuse for narrowed and full stages.
`reusePassedTestResults` shares individual passing results across sibling shards, including their narrowed and full variants.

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
- Tier 2 declines unmapped non-Python files and uncovered paths outside collection.
  Missing patches, invalid Python, and unreadable pytest dependencies can also stop selection.
  Import effects require a bound or a sanity suite. See [selection gates](cbts/coverage/selection/SELECTION.md#3-the-decline-gates).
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
