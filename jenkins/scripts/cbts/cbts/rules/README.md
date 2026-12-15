<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# rules/

One rule per file; each inherits from `Rule` in `base.py`. Shared lookup
helpers live in `_helpers.py`. See the top-level [README](../../README.md)
for the overall CBTS architecture.

## Current rules

| File | Class | Scope | Triggers on |
|---|---|---|---|
| `python_formatting.py` | `PythonFormattingRule` | `noop` | Python files with verified equivalent complete ASTs and unchanged comments |
| `waives.py` | `WaivesRule` | `waiveonly` | `tests/integration/test_lists/waives.txt` |
| `maintenance.py` | `MaintenanceRule` | `maintenanceonly` | Isolated changes to `jenkins/config/maintenance_stages.txt` |
| `vendor.py` | `VendorRule` | `noop` | Verified vendor lock and patch updates alongside their managed source changes |
| `tests_def.py` | `TestsDefRule` | `testdefonly` | `tests/**/*` (any file under tests/) |
| `test_list.py` | `TestListRule` | `testlistonly` | `tests/integration/test_lists/test-db/*.yml` |
| `visual_gen.py` | `VisualGenRule` | `visualgenonly` | `examples/visual_gen/**`, `scripts/visualgen_eval/**`, `tensorrt_llm/_torch/visual_gen/**`, `tensorrt_llm/media/**`, `tensorrt_llm/visual_gen/**` (each excl. docs), the exact VisualGen serve schema, `cpp/cmake/modules/modeling_v2.cmake` and `cpp/tensorrt_llm/modeling_v2/common/familyLibrary.version` |
| `spec_dec.py` | `SpecDecRule` | `specdeconly` | `tensorrt_llm/_torch/speculative/**`, `tensorrt_llm/models/{eagle,medusa,redrafter}/**`, `examples/{eagle,medusa,redrafter,draft_target_model,ngram}/**`, `examples/llm-api/llm_speculative_decoding.py` (each excl. docs) |
| `modeling_v2.py` | `ModelingV2Rule` | `modelingv2only` | `tensorrt_llm/_torch/modeling_v2/**`, `cpp/tensorrt_llm/modeling_v2/**`, `cpp/cmake/modules/modeling_v2.cmake` (excl. docs); per target or family for changes under `models/` and `catalog/<category>/`, from paths and imports |
| `agent_flow.py` | `AgentFlowRule` | `agentflowonly` | `agent-flow/**` (excl. docs and out-of-scope metadata) → the single `CPU-AgentFlow-UnitTest` stage; not test-db-driven |
| `openengine.py` | `OpenEngineRule` | `openengineonly` | `tensorrt_llm/grpc/openengine/**` (excl. docs) → the `l0_cpu` block containing `unittest/grpc/openengine/` |
| `docs.py` | `DocsRule` | `docsonly` | Outside noop paths: `docs/**` and verified Python docstring edits → `CPU-Build_Docs` plus documentation-related CPU tests; other `**/*.md` / `**/*.rst` → `CPU-Build_Docs` only |
| `import_sanity.py` | `ImportSanityRule` | `importsanityonly` | Python import/definition edits; existing package sanity with runtime coverage retained for mixed files |
| `out_of_scope.py` | `OutOfScopeRule` | `noop` / `testsonly` | Reviewed metadata paths, root issue-template, developer-assistant, and agent-skill (`skills/`) folders, `.gitignore` at any depth, conventional clang filenames under `cpp/`, verified static-check-only `pyproject.toml` edits, QA/dev lists, timing caches, microbenchmarks, and CBTS infrastructure |

## MaintenanceRule

For a maintenance-only PR, keep package sanity and every stage restored by
removing an entry from the maintenance list. Preserve full test lists and all
shards. Expand wildcards against the static stage inventory for reporting and
pass the patterns to Jenkins for jobs created at runtime. Only `*` is special.
The command scope and effective maintenance list still apply. Follow the
[recovery procedure](../../../../AGENTS.md#stage-maintenance) to explicitly
request and confirm all recovered stages before merging.

Pauses and reason-only edits keep package sanity. Mixed PRs and unavailable
or invalid maintenance diffs defer to normal CI so another rule cannot narrow
a restored stage.

## VendorRule

Recognize root and scoped `3rdparty/vendor_sources.lock.yaml` files. Only the
tree and patch digests of existing entries may change. The vendor tool checks
the current tree and patch, reverses the patch in an isolated temporary
directory, then applies the previous patch and verifies the previous tree.
No upstream checkout or network access is needed.

Every changed managed path must appear in the PR. Only the verified lock and
patch files are claimed. The source edits still go through the usual rules
and coverage compatibility checks. A missing diff, digest mismatch, source
revision change or unpaired patch leaves the metadata unclaimed.

## ImportSanityRule

Uses old/new AST scopes to identify import/definition edits. The original AST binding,
consumer, local-caller and external-reference analysis takes precedence: supported edits
remain in the coverage residual until their complete impact bound is validated. A successful
bound retains the affected tests and does not request package sanity by itself.

Unsupported pure import files are claimed with `importsanityonly`, without requiring a touch
DB. Unsupported mixed files retain runtime coverage. If a statically supported import cannot
be bounded during reference/coverage resolution, only its import obligation falls back to
sanity; runtime qualnames are independently checked, including old bodies of deleted functions.
Files without test-attributed coverage contribute no local runtime cases. Tier 2 retains
direct coverage and requests the same full sanity suite for shared pytest state, even
without an import edit. Standalone callers must opt in to scheduling each sanity fallback.

Sanity fallback sets `sanity_required=True`. Existing PackageSanityCheck stages run the full
`tests/integration/test_lists/test-db/l0_sanity_check.yml`, even when another rule edits that
list. Other rules' tests remain additive. There is no independent import inventory. Sanity is
basic functionality coverage, not a complete functional bound for unresolved import effects.

## PythonFormattingRule

Claims Python files only after the raw patch matches the checked-out source
and both complete source images have identical ASTs, including docstrings and
type comments. Comment text must also match, preserving encoding and lint
directives. Missing or mismatched patches, syntax errors, empty pre-images,
and explicit rename/mode changes retain their normal impact. Repeated patches
for old/new rename paths are not classified as formatting.

Verified files are excluded from source rules and contribute `scope=noop`;
the entry point still retains the always-run CPU stages. A mixed PR continues
through the normal rules for every remaining changed file.

## DocsRule

Claims every file under `docs/` plus Markdown and reStructuredText files
anywhere in the repository, excluding paths recognized by `is_out_of_scope`.
The same exclusion applies to Python docstring contributions. Every claim contributes the literal
`CPU-Build_Docs` stage, which runs Doxygen and Sphinx `make html`. Changes under
`docs/` additionally select registered documentation-related CPU tests: docs
helpers, API stability, tools, usage/telemetry, serving-schema validation, and
model-loader documentation checks. A parent YAML entry retains its complete
suite and options. This preserves tests reading `model-express.md` and importing
the extensions under `docs/source/_ext/` without running unrelated CPU entries.
If the CPU test-db blocks or stages cannot be resolved for a `docs/` change, the rule forces fallback instead
of silently running docs alone. Markdown and reStructuredText outside `docs/`
run only the docs build, matching the legacy Docs path without adding unrelated
CPU tests.

On a docs-only PR, `L0_MergeRequest.groovy` skips the SBSA build track, so the
resolved `CPU-Generic-arm-*` stage is recorded in `affected_stages` but is not
launched; the x86 CPU stage supplies the CPU validation. Mixed PRs continue to
follow the normal architecture gates. Documentation files inside another rule's
source prefix remain excluded from that source rule, and mixed documentation
and targeted-test changes combine by unioning their stages.

The rule also consumes verified docstring edits in existing Python modules,
classes, and functions. The input analyzer checks the unmodified patch against
the post-image, parses both images, and separates literal docstring lines from
code lines. A Python file with only those edits is claimed by `DocsRule` and
excluded from the other rules. For a mixed file, the rule contributes the docs
build and the same documentation-related CPU tests without claiming the file; other rules and
coverage analyze the remaining executable edits. The original patch remains
available to coverage to reconstruct the pre-image. Selections combine by
union, including the independent docs stage when coverage narrows the residual.

Missing or mismatched patches, unparsable source, ambiguous scope identities,
new definitions, and docstrings sharing a line with executable statements keep
their normal code impact. Assigned strings, f-strings, non-leading string
expressions, and explicit `__doc__` assignments are executable changes. This
policy treats recognized literal docstring edits as low-risk documentation;
it does not infer a complete graph of runtime docstring consumers.


## WaivesRule

Reads `+`/`-` lines from the diff, normalizes each to a test id, then for
each id walks the pytest parent chain (function → class → file → dir).
The first matching level in each test-db context becomes the Layer 3 filter
prefix for that context's matching blocks. Stages whose `mako` matches a
selected block's `condition` go into `affected_stages`.

Outcomes:

- No actionable diff (whitespace / comment-only) → `scope=noop`.
- All ids unmatchable → `scope=noop`. The waived test isn't in any
  pre-merge YAML, so adding/removing its SKIP doesn't affect what runs.
- Some ids matched → `scope=waiveonly`; unmatchable misses are noted in
  the reason and ignored for narrowing.
- `sanity_relevant=True` when any matched block belongs to
  `l0_sanity_check`.

## TestsDefRule

Changes to `tests/integration/defs/perf/test_perf.py`, its shared `utils.py`,
or their statically discovered imported helpers also select
`unittest/others/test_perf_qa_functional.py` in the CPU test list.
This protects the QA harness without scheduling a GPU benchmark. Existing
PerfSanity matches are retained for shared helpers; helpers imported only by
the QA test select its CPU coverage. Missing CPU coverage forces fallback.

For each file under `tests/` in the diff:

1. `git_path_to_yaml_key` translates the repo path to a YAML namespace
   key, or returns `None` for paths outside YAML's view (top-level
   integration `conftest.py`, dirs no YAML entry references such as
   `tests/integration/test_input_files/`).
2. `_compute_anchors` parses the diff's post-image line numbers and maps
   them through the file's AST to produce one of:
   - function-level anchors `path::Class::method` (every changed line
     lands in a `test_*` function inside a `Test*` class), or
   - file-level anchor `path` (any line lands at module scope, AST parse
     fails, or the file is unreadable — the latter covers .yaml/.txt/
     .json/etc. data files).
   Decorator lines count as part of what they decorate: `_scope_start_line`
   extends each node's range up over its `decorator_list`, so editing
   `@pytest.mark.parametrize` stays at method level and a class-level
   `@skip_pre_blackwell` stays at class level instead of dropping to
   module scope.
   Python helper modules instead query the shared `RepositoryReferenceIndex`.
   A complete set of direct `test_*.py` importers becomes the anchors; an
   ambiguous, dynamic, transitive, or non-test importer retains the directory
   fallback.
   For a changed `test_*.py` module, directly importing L0 test modules add
   file-level anchors alongside the changed file's own anchors. This covers
   tests that also provide shared code to separately registered tests.
   ModelingV2 tests also have explicit groups spanning component directories.
   For the named test and helper inputs, a whole-file fallback adds their
   group to the ordinary anchors. Function/class anchors retain precise
   selection where test-db registers files or functions; directory registrations
   retain their associated directories. MiniMax-M3 MoE groups pair target tests
   with their matching target router configuration, while collective-launch
   helpers select their target scope and that configuration. SM103 communication groups span `comm/` and
   `ops/comm/`; the GLM GEMM group spans `gemm/` and its router test in
   `ops/gemm/`. Inputs on both sides of these component boundaries select the
   same group. The GLM spec launch helpers retain the target-root MTP CPU guard;
   guard changes retain the GR100 spec selection without adding other
   CPU siblings. YAML block and hardware conditions still determine where each
   group runs. The shared FP4 helper selects the ModelingV2 test subtree, and
   the K3 engine helper selects its target subtree.
3. `lookup_paths_into_block_filters` calls `find_match_for_path`
   (bidirectional pytest-tree lineage) for each anchor; matches feed
   `block_filters`. For non-`test_*.py` paths, the lookup walks up
   enclosing directories to the narrowest YAML-covered ancestor — so
   `disaggregated/test_configs/foo.yaml` lifts to `disaggregated/`,
   `unittest/api_stability/references/llmapi.yaml` lifts to
   `unittest/api_stability/`.

### Shared perf model paths

When `_model_paths.py` changes only literal entries of `MODEL_PATH_DICT`,
`perf_model_paths.py` reconstructs and verifies the pre-image from the raw
patch and computes the added, removed, and modified keys. Other module
statements must remain AST-equivalent. Direct import discovery must be
complete and restricted to the known perf consumers, whose table usages
must be model-name membership checks or lookups (including the historical
sanity-side dictionary copy with literal overrides).

Explicit `test_perf` parameters identify the model directly. For
`test_perf_sanity::test_e2e`, the adapter reads the default aggregated or
disaggregated config YAML and includes all its `model_name` fields, including
server and client overrides. Server selection is deliberately over-included.
Only cases with resolved model names disjoint from the changed keys are
removed. Missing, malformed, dynamic, or unfamiliar configs, runtime config
directory overrides, changed default config locations, coarse test targets,
and unsupported table usages retain the affected consumer's cases. Unknown
importers, module edits beyond the table, or an unverifiable patch restore
the existing helper-selection fallback.

Selected parameterized cases remain exact filters through YAML rendering
and stage test counts; file-level contributions from other changed files
still combine by union. This refinement does not change multi-GPU scheduling
or approval gates. Recipe matching and model-specific branches in
`test_perf.py` are outside this adapter's scope.

### Deletion-only diffs

Deleted lines have no post-image position. `iter_diff_post_line_numbers`
anchors them to the next surviving line, which can land outside the scope
they were deleted from — between two classes for a `.py` file, or on the
next model section for a reference YAML. Rather than widening to
file/dir level, both paths re-read the deleted side from the diff's own
pre-image view (`iter_diff_pre_image`: context + `-` lines, in-hunk
order), where a deleted class's `class` statement or a deleted section's
key line is directly visible:

- `.py`: first reconstruct the complete pre-image from the raw patch,
  verifying its context and added lines against the checked-out source.
  AST mapping then combines the deleted lines' old test scopes with the
  added lines' new scopes, including decorators. This keeps a top-level
  test's decorator replacement scoped to that test and preserves both
  sides of a rename. Module-level changes retain the file fallback.
  If reconstruction fails, `_recover_deleted_scope_anchors` uses the
  hunk-local class attribution from `_py_class_scopes_from_deletions`.
- reference YAML: `_yaml_top_keys_from_deletions` reads `-` lines,
  `iter_diff_added_post_line_numbers` reads `+` lines off the post-image.

The hunk-local readers return `None` — forcing the file-level fallback —
when a `-` line's owning scope is not visible inside its hunk, since only
3 context lines are guaranteed. Complete-source AST mapping uses pre-image
line numbers from the raw patch. Never derive these from normalized diffs:
`strip_noop_diff_lines` drops blank / comment-only `-` lines, shifting every
later pre-image number.

### accuracy/references/*.yaml

Top-level keys name what a section is a reference for, and resolve to
anchors under `accuracy/` (including nested test directories) so the lineage walk matches every
parametrization:

- HF model name (15 of the 16 files) → test classes carrying that
  `MODEL_NAME = "<hf>"` literal. A diff under
  `meta-llama/Llama-3.1-8B-Instruct:` narrows to
  `accuracy/test_*.py::TestLlama3_1_8BInstruct` rather than the whole
  `accuracy/` subtree.
- `TestC::test_m` id (`acceptance_length.yaml` only) → that method in
  every module defining it on `TestC`. An unverified suffix keeps the
  class, covering inherited tests, and includes namespace consumers.
- Other acceptance keys, such as `ModelingV2Target::mtp3`, select every
  test class containing a reference literal with the same namespace
  (`ModelingV2Target::`). This also covers variants constructed with string
  suffixes or f-strings. A namespace in a module-level constant or helper
  selects the test file. Variant names do not name pytest methods;
  unresolved keys retain the directory fallback.

Resolving to *no* anchor is a zero-impact claim, not a failure, when the
changed keys are also absent from the post-PR YAML: that is the shape of
a test-pruning PR, which drops a reference section and its test in one
commit, so nothing left in the tree can read it. Keys that survive in
the YAML but resolve to no test keep the dir-level fallback — some test
this rule failed to resolve may still read them.

Outcomes:

- Path is out-of-namespace (`git_path_to_yaml_key` returns `None`):
  - basename is `test_*.py`: claimed as noop — pytest doesn't auto-import
    test files into other tests, so an L0-unreferenced standalone test
    file has no impact on what L0 runs.
  - basename is conftest / `__init__` / a helper / data file: unhandled
    — Selector reports it and falls back. Could be implicitly imported
    (top-level conftest, sys-path helpers, test input fixtures).
- Path is in-namespace but its anchors match no YAML entry — no
  YAML-covered ancestor at any walk-up level, or a zero-impact claim
  from the accuracy-reference path: claimed as no-narrow contribution
  (`scope=noop` if all paths are like this; a miss-note in the reason
  on partial-narrow runs).
- Block-filter coverage ≥ `BLAST_RADIUS_FRACTION` (0.8) of total YAML
  blocks: `scope=None` (rule cannot usefully narrow — fallback).
- `sanity_relevant` / `perfsanity_relevant` follow from the matched
  blocks' YAML stem.

## TestListRule

Per touched `test-db/*.yml`, classifies each `+`/`-` line:

- Comment / blank → ignored.
- Indented `- <pytest_id>` (entry within a block) → recorded as added or
  removed.
- Anything else (top-level `- condition:`, mako edits, structural shifts)
  → `structural` list.

Only **added** entries drive narrowing; removals don't need verification
(the test either still runs elsewhere or is fully retired).

Outcomes:

- Any structural change → `scope=None` (Layer 2 stage matching depends
  on `condition`/mako; fallback).
- No additions (only removals or comment-only edits) → `scope=noop`.
- All added entries unresolvable against the post-PR YAML → `scope=noop`
  (the entries don't appear in any block).
- Some added entries resolved → `scope=testlistonly`; unresolved entries
  are noted in the reason and ignored for narrowing.

## VisualGenRule

Claims source files under `examples/visual_gen/`,
`scripts/visualgen_eval/`, `tensorrt_llm/_torch/visual_gen/`,
`tensorrt_llm/media/`, `tensorrt_llm/serve/api/visual_gen/`, and
`tensorrt_llm/visual_gen/` (excluding documentation,
which `DocsRule` handles). It also claims the exact generated schema
`tensorrt_llm/schemas/trtllm-serve-visual-gen-config.schema.json`.
Fused-DiT paths stay unclaimed:
those diffs also touch `inplace_info()` in
`tensorrt_llm/_torch/compilation/utils.py`, which no VG rule claims.
Image suffixes are intentionally NOT excluded: VG ships reference images
used as test fixtures (e.g. `examples/visual_gen/cat_piano.png` and
`examples/visual_gen/serve/media/woman_skyline_original_720p.jpeg` are
loaded by `tests/unittest/_torch/visual_gen/`), so edits to them must
still force VG stages.

A family in `_torch/visual_gen/modeling_v2/models/<family>/` with a `pipeline_registry.py` selects its routed suites under `visual_gen/modeling_v2/<family>/` and its mirrored unit tests. A family router or native family change runs the family. Changes under the Modeling V2 catalog also select the VisualGen targets that transitively import the entry.

VisualGen native libraries build with `cpp/cmake/modules/modeling_v2.cmake` and link `cpp/tensorrt_llm/modeling_v2/common/familyLibrary.version`. A change to either selects the native CMake test and the consumers of every VisualGen native source, together with `ModelingV2Rule`'s selection under `testsonly`. A VisualGen V2 native source in a family without `pipeline_registry.py` selects every VG entry.

Changes under `_torch/visual_gen/modeling_v2/catalog/` select the mirrored operation tests, the routed targets that import the operation directly or through helpers, and the CPU operation-contract checks. Changes to a routed family or target’s `ops/` also run the CPU contract checks. Changes to the shared `OpWrapper` base select every routed VisualGen family and its catalog consumers.

The wheel attribution scan ignores the headers under `_torch/visual_gen/modeling_v2/` as TensorRT-LLM files. A change to such a header also keeps `unittest/_torch/modeling_v2/test_modeling_v2_native_attribution.py`, the only CPU check of these headers for code of a different project. `scripts/attribution/scan/metadata/README.md` ("Limits of the check") lists the headers that this check does not find. If no pre-merge CPU stage runs that check, the rule keeps the baseline fallback.

VisualGen has no `condition.terms.backend` of its own; VG entries
live in `backend: pytorch` and `backend: tensorrt` blocks. A block
"belongs to VG" iff any of its `tests:` entries lives under a dedicated
`visual_gen/` test path or is the VisualGen perf-sanity entry under
`perf/`.

For each matched block, `block_filters` keeps only the VG entries.
Non-VG siblings in the same block stay governed by other rules.
Schema changes additionally keep the complete
`unittest/llmapi/test_trtllm_serve_config_schemas.py` validation entry (or
its enclosing test-directory entry). Missing validation stages force fallback.
Other generated schemas remain unclaimed.

Shared serving validation: changes under `tensorrt_llm/visual_gen/` or
`tensorrt_llm/media/` also keep every entry in `l0_cpu`, plus shared test
families under `test_e2e.py`, `examples/serve`, `disaggregated`, `llmapi`,
`unittest/llmapi`, and `unittest/disaggregated`. These cover public config,
protocol/media imports, normal and disaggregated serving, multimodal requests,
and online benchmarks. PackageSanityCheck and PerfSanity remain enabled.

The CPU suite must contain runnable API stability, serve-schema, lazy-server
import, and lazy-model-zoo validation. The serving chat/completions examples and
config-override precedence test must also resolve to candidate stages, including
Post-Merge, OnDemand and multi-GPU stages. The selector checks that validation
exists and adds it to the candidate set; Groovy applies the user's execution
scope downstream. Missing, unmapped or filtered required validation keeps
`scope=None`. Public changes therefore get a wider
test set than internal VG changes without requiring all unrelated GPU tests.

Changes under the VisualGen HTTP serving package
(`tensorrt_llm/serve/api/visual_gen/`) select VisualGen tests. Its references
from outside the package are limited to the VisualGen composition root and
launcher, the routing table, the lazy re-export in
`tensorrt_llm.serve.openai_protocol`, and the VisualGen benchmark client.
`tests/unittest/llmapi/apps/visual_gen/test_visual_gen_import_isolation.py`
asserts this (the static import graph, a runtime check per serving role and
CLI entry point, and the placement of VisualGen tests under `visual_gen/`
paths); if it fails, the prefix can no longer be treated as internal.

Outcomes:

- No VG source, imported catalog or shared native build changes → rule returns `None`.
- VG source touched, all internal (`examples/visual_gen/**`,
  `scripts/visualgen_eval/**`, `tensorrt_llm/_torch/visual_gen/**`, or
  `tensorrt_llm/serve/api/visual_gen/**`)
  → `scope=visualgenonly`;
  sanity off (VG changes don't affect wheel sanity); perfsanity on iff
  a matched block lives in `*perf_sanity*`.
- VG source touched, any outward-facing path under
  `tensorrt_llm/visual_gen/` or `tensorrt_llm/media/` → `scope=visualgenonly`
  with shared serving, full CPU, package sanity, and performance sanity.
  Missing required shared validation → `scope=None` (fallback).
- VG source touched but no VG block found anywhere (defensive) →
  `scope=None` (fallback).

## SpecDecRule

Path-only rule. Claims source files under `tensorrt_llm/_torch/speculative/`,
`tensorrt_llm/models/{eagle,medusa,redrafter}/`,
`examples/{eagle,medusa,redrafter,draft_target_model,ngram}/`, and the
single file `examples/llm-api/llm_speculative_decoding.py` (excluding
documentation paths, which `DocsRule` routes to `CPU-Build_Docs`). Other suffixes —
including images — are NOT excluded: a binary asset under a spec-dec
path could be a test fixture, so the rule keeps claiming them and
forces spec-dec stages to re-run.

Block selection — entry-pattern based only:
Spec-dec has no `condition.terms.backend` of its own; entries live in
`backend: pytorch` and `backend: tensorrt` blocks. A block "belongs to
spec-dec" iff any of its `tests:` entries matches one of the stable
markers in `_SPEC_ENTRY_PATTERNS`:

- Filename / method-name markers: `test_eagle`, `test_medusa`,
  `test_redrafter`, `test_ngram`, `test_draft_target_model`,
  `test_ad_speculative_decoding`, `unittest/_torch/speculative/`,
  `test_spec_decoding_metrics`, `test_llmapi_speculative_decoding`,
  `speculative_decoding_bls`, `test_kimi_k3_specdec`, `test_mtp`.
- MTP parametrize-id markers: `mtp_nextn` (filtered — see below),
  `_mtp` (covers `throughput_mtp`, `*_mtp1`, `*_mtp3` suffixes).

For each matched block, `block_filters` keeps only the spec-dec entries.
Non-spec-dec siblings in the same block stay governed by other rules.

`mtp_nextn=0` carve-out: those parametrizations test MTP-disabled
baseline behavior, not the spec-dec code path. `_entry_is_spec` drops
the bare `mtp_nextn` signal when the entry also contains
`mtp_nextn=0`; another spec-dec marker must match for the entry to
qualify. As of May 2026 all 183 active `mtp_nextn=0` entries lack any
other marker and are therefore dropped.

No outward fallback needed: the only non-spec-dec eager import of
spec-dec types is `tensorrt_llm/commands/build.py` pulling
`SpeculativeDecodingMode` from `tensorrt_llm/models/modeling_utils.py`,
which lives outside `_SPEC_SRC_PREFIXES` and therefore is never claimed
by this rule. PRs that touch `modeling_utils.py` naturally fall back to
baseline.

Outcomes:

- No spec-dec source files in the diff → rule returns `None`.
- Spec-dec source touched → `scope=specdeconly`; sanity off (spec-dec
  changes don't affect wheel sanity); perf-sanity follows the matched
  blocks (True iff any matched block lives in `*_perf_sanity*` yaml).
- Spec-dec source touched but no spec-dec block found anywhere
  (defensive) → `scope=None` (fallback).

## ModelingV2Rule

Path and import rule. Claims non-documentation source changes under
`tensorrt_llm/_torch/modeling_v2/`, the self-contained second modeling
path (one flat forward per checkpoint/arch/parallel triple, assembled
from a catalog of op wrappers), including each family's native code
(`models/<family>/csrc/`, `models/<family>/<target>/csrc/`: one torch-op library
per model family, loaded only when routing picks one of the family's targets),
plus what every family library shares: `cpp/tensorrt_llm/modeling_v2/` and the
native build module `cpp/cmake/modules/modeling_v2.cmake`.

Scope — per target, per family, else all of modeling_v2. Targets are
defined by code, and the test tree mirrors the code tree. A directory
`models/<family>/<target>/` is a target when a function in the family's
`routing.py` decorated with `@routes(...)` returns a class that `routing.py`
imports with `from .<target>... import <Class>`. Its tests are
`unittest/_torch/modeling_v2/models/<family>/<target>` and
`accuracy/modeling_v2/<family>/<target>`. Everything else under
`models/<family>/` is family code. When `routing.py` is missing, does not
parse, or returns anything else, every path of the family is family code and
the whole family's tests stand in for those of its targets. The CPU check
`tests/unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py` requires
every target to have an accuracy directory and every accuracy directory to
name a target.

| Changed file | Selects |
|---|---|
| Any file in a target, native code included | That target's tests |
| Python family code | Its mirror unit directory under `models/<family>/`, else the family-level unit tests (test files directly in the family's unit directory and its non-target subdirectories); plus the tests of every target that imports it, and every unit test file that imports it |
| Python family code no target imports (such as `routing.py`) | The whole family: `unittest/_torch/modeling_v2/models/<family>` and `accuracy/modeling_v2/<family>`; plus every unit test file that imports it |
| Non-Python family file | The whole family |
| Python file under `catalog/<category>/` | `unittest/_torch/modeling_v2/<category>` plus the tests of every target that imports it and every unit test file that imports it; every modeling_v2 entry if that directory does not exist |
| Any other file: `catalog/_op.py`, files directly under the subtree, `models/` or `catalog/`, the shared native build | Every modeling_v2 entry |

The MiniMax SM107 TP2, TP4 and TP8 router tests live under their respective
`models/minimax_m3/minimax_m3_nvfp4__sm_107__tpN/ops/moe/` directories and
are selected with those targets. Explicit M3 family-source associations also
retain named communication and MoE cases outside the mirrored unit prefixes.
These associations add file prefixes rather than the whole family or target.

The rule reads imports from the checkout, which in CI is the PR head: it
parses every Python file of the subtree and of `tests/unittest/_torch/modeling_v2/`
once per run. Imports and routing are read by `modeling_v2_source.py`, a
standard-library-only module that the CPU check above loads by path, so the
rule and the check read imports the same way. Relative imports, package `__init__` files, imports inside
functions and constant `importlib.import_module` calls count, also when the
file binds `import_module` to another name. A module depends on its own
packages as well, since importing it runs their `__init__` files. A computed
`import_module` argument counts as importing every module under the file's
directory. Names under the subtree count whether or not their file exists, so
a deleted or moved module still selects the targets and tests that import it.

"Every unit test file that imports it" means any `test_*.py` under
`unittest/_torch/modeling_v2/`, mirror directory or not, that imports the
changed module or a module that reaches it, directly or through a test helper.
Tests import helpers (`_validating`, `_cells`, `_k3_*`, ...) by bare name after
putting different directories on `sys.path`, so a bare name matches every file
of that name in the unit test tree. This over-selects rather than misses.
A multi-GPU test that calls `_rank_job.run("<entry>", ...)` counts as
importing `_<entry>_op_matrix.py`, the launcher its ranks import, so it is
selected when the code that launcher reaches changes.

Import paths stop at the files directly under the subtree, `models/` or
`catalog/`, since those reach every family. A file that does not parse widens
import-based selection to the whole family or to every entry. Selections of
several files union.

A covering directory entry is retained when no more specific entry exists,
unless it ignores that path. Whole-tree unit checks directly under
`unittest/_torch/modeling_v2/` and the shared FP4 test-helper CPU guard at
`unittest/_torch/modeling_v2/moe/test_modeling_v2_fp4_test_helpers.py` are always
retained. If no modeling_v2 entry matches, the rule falls back to baseline.

`.md` exclusion carries more weight here than elsewhere: every catalog
entry ships a contract document, so roughly a fifth of the subtree is
Markdown. Claiming those would let a documentation-only PR pull in
multi-GPU GB300 stages. Other suffixes are NOT excluded — a data file
under the subtree could be a fixture, so the rule keeps claiming it
(safe over-run).

Block selection — entry-pattern based only:
modeling_v2 has no `condition.terms.backend` of its own; its entries sit
in `backend: pytorch` blocks beside everything else. A block belongs to
modeling_v2 iff one of its `tests:` entries matches
`_MV2_ENTRY_PATTERNS`:

- `unittest/_torch/modeling_v2/` — the unit tests. `l0_b300` has one entry
  per GPU-run top-level file, catalog category and target (Kimi K3's flat
  family directory has one entry per file), so the selected prefixes map
  onto entries. `comm/` runs on `l0_gb300_multi_gpus` for the 4-rank
  collectives, and the `cpu_only` files run on `l0_cpu`.
- `accuracy/modeling_v2/` — the accuracy tests, one directory per target.
- `test_modeling_v2_` — any future unit file named by the subtree's convention.

The markers are exact by construction rather than by luck: the unit
tests and the accuracy tests each live in their own `modeling_v2/`
directory. So unlike `SpecDecRule`'s
`mtp_nextn`, no substring here can claim an unrelated entry and no
carve-out is needed.

Outward fallback: not needed, and by design rather than by accident.
Nothing beyond the resolver module is imported unless `LLM(modeling_v2=...)`
is on — the model loader calls `modeling_v2_resolve_on_all_ranks`, which
returns immediately when the switch is off, and the routing modules are
imported lazily behind it. The callers outside the subtree,
`tensorrt_llm/_torch/pyexecutor/model_loader.py` (decides) and
`tensorrt_llm/_torch/models/modeling_auto.py` (reads the decision off
`ModelConfig`), are deliberately left unclaimed: a change to the shared
resolver falls back to baseline, which is what it deserves.

`sanity_relevant=False` — the subtree ships no user-facing entry point
and is not imported by `trtllm-serve` or by `import tensorrt_llm`, so
none of it is what PackageSanityCheck verifies about the wheel.
`perfsanity_relevant` is dynamic (True only if a matched block lives in
a `*_perf_sanity*` yaml); there are no modeling_v2 perf-sanity entries
today, so it aggregates to False.

Source changed but no modeling_v2 block in any yaml (defensive) →
`scope=None` (fallback).

## OpenEngineRule

Claims non-documentation source changes under `tensorrt_llm/grpc/openengine/` and keeps only test-db
entries under `unittest/grpc/openengine/`. The stub-based tests are registered in `l0_cpu.yml`, so
they explicitly resolve to `CPU-Generic-x86-1` / `CPU-Generic-arm-1` — one split each.
CBTS adds no unrelated CPU tests to this selection. `test_capability_conformance.py` builds a real `LLM` and so is registered in `l0_a10.yml`,
adding `A10-PyTorch-*`: an OpenEngine change does pull one GPU shard. Any GPU serves — the model is
TinyLlama-1.1B — so it sits with the other gateway tests rather than claiming a scarcer type.
OpenEngine's private bindings and gRPC runtime are base package dependencies, so no stage-name guard
decides which gateway a shard can import. If no OpenEngine test entry is registered, the rule
returns `scope=None` and falls back to the baseline rather than silently skipping coverage.

Tests under `tests/unittest/grpc/openengine/` remain owned by `TestsDefRule`;
source-plus-test changes combine through the `testsonly` scope family.

## OutOfScopeRule

Claims changes outside product-test selection, including reviewed metadata, issue
templates, developer-assistant configuration, QA/dev lists, timing caches,
microbenchmarks, and verified static-check-only pyproject edits. These contribute
`scope=noop` without CPU stages. Every rule owns its test contributions; the
entry point never appends a generic CPU suite. Coverage Tier 2 retains its
separate policy of preserving CPU tests; fallback uses the baseline pipeline.

CBTS infrastructure changes contribute `scope=testsonly` with the registered
`unittest/scripts` CPU suite, including CBTS regression tests. Missing CPU scripts
registration forces fallback. Other out-of-scope files in the same PR add no
CPU tests. Build and repository checks remain upstream.

`OUT_OF_SCOPE_EXACT_PATHS` lists reviewed metadata files by complete repository
path. A new YAML, JSON, TOML, or template file is not automatically exempt,
including at the repository root or under `scripts/` and `jenkins/`.

| Paths | Purpose |
|---|---|
| `.github/CODEOWNERS` | Repository ownership metadata |
| `LICENSE` | License metadata packaged by the upstream build |
| `.pre-commit-config.yaml`, `agent-flow/.pre-commit-config.yaml` | Pre-commit checks |
| `.clang-format`, `.clang-tidy`, `.clangd`, `.cmake-format.json`, `.editorconfig`, `.cursorignore` | Formatting and editor settings |
| `.coderabbit.yaml`, `.nspect-allowlist.toml` | Review and security checks |
| `scripts/bandit.yaml`, `jenkins/license_cpp.json` | External checks |
| `legacy-files.txt`, `ruff-legacy.toml`, `ruff-legacy-baseline.json` | Legacy lint configuration |
| `scripts/templates/precommit-legacy-files.j2`, `scripts/templates/pyproject-format-exclude.j2`, `scripts/templates/ruff-legacy.toml.j2` | Lint configuration templates |
| `scripts/check_mock_interfaces.py`, `tests/test_common/interface_checks.py`, `tests/test_common/interface_checks.md` | Advisory mock-interface checks and documentation |

`OUT_OF_SCOPE_PREFIXES` covers the complete root directories
`.github/ISSUE_TEMPLATE/`, `.codex/`, `.claude/`, and `skills/`, including new
files and all file types. `skills/` holds agent skills published to the NVIDIA
skills catalog; NVSkills CI validates and signs them instead of L0. The trailing
slash preserves the directory boundary: sibling paths such as
`.github/workflows/`, `.claude-extra/`, and `skills-extra/`, and nested paths
such as `nested/.codex/` and `nested/skills/`, are not exempt. Markdown, reStructuredText, and Python
docstrings inside exempt subtrees do not contribute a docs stage. The input
loader leaves those Python files available for `OutOfScopeRule` to claim.

`OUT_OF_SCOPE_FILENAMES` recognizes the exact basename `.gitignore` at every
repository depth, including future directories. Git uses that complete name;
`fixture.gitignore`, `.gitignore.bak`, and `.gitignore-template` are not exempt.

`OUT_OF_SCOPE_DIRECTORY_FILENAMES` additionally recognizes the complete
basenames `.clang-format`, `.clang-tidy`, and `.clangd` under `cpp/`.
Directory patterns match the complete parent path; `cpp/**` includes its
descendants. A file such as `cpp/kernels/runtime.clangd` is not exempt. There
are no general file-extension exemptions in this rule.

Product configuration, fixtures, workflows, dependency lists, and unrecognized
metadata continue through the other rules or fallback. Root `.txt` files are
not generally exempt.

A repository-wide tracked-file scan on 2026-10-15 examined 16,405 paths.
`.gitignore` does not filter tracked source out of checkout or the explicit
wheel staging process. `.gitattributes` remains
outside this rule because it controls LFS, text conversion, and export behavior;
`.dockerignore` controls the actual Docker build context and also stays outside.
`.devcontainer/` has no subtree exemption: `devcontainer.json`
invokes `make_env.py`, which can run `make -C docker devel_build`, and Compose
settings change the local container environment. Current Jenkins pipelines do
not directly consume these files, but local build inputs still require normal
analysis or fallback. CI workflows, image tags, runtime example inputs,
test fixtures, pytest settings, requirements, and build files retain their other
rules or fallback. Outside exempt subtrees, Markdown and reStructuredText remain
owned by `DocsRule`.

Outside exempt subtrees, `pyproject.toml` mixes static checks with packaging and
dependencies. The rule
claims it only when a verified raw patch reconstructs the pre-image and every
non-comment line outside `tool.ruff`, `tool.isort`, `tool.yapf`, `tool.codespell`,
`tool.autoflake`, and `tool.pyrefly` tables remains unchanged. This applies at any
depth. Missing patches, unreadable/new/deleted files, multiline strings, quoted
headers, and ambiguous section syntax remain unclaimed. The conservative section
walker does not require a new TOML dependency on Python 3.10.

The existing subtree exemptions also remain:

- `tests/integration/test_lists/qa/` — QA-only test lists, separate
  nightly workflows.
- `tests/integration/test_lists/dev/` — developer-side artifacts, no L0
  consumer.
- `tests/integration/defs/.test_durations` — pytest-split timing cache.
- `tests/integration/defs/test_durations/` — per-cluster timing files.
- `tests/integration/defs/agg_unit_mem_df.csv` — worker parallelism metadata.
- `tests/microbenchmarks/` — benchmarking scripts, no L0 stage.
- `jenkins/scripts/cbts/` — selection infrastructure.

Image extensions (`.png`, `.jpg`, `.jpeg`, `.gif`, `.svg`, `.webp`) are
intentionally NOT claimed: image files anywhere in the repo can be test
fixtures (e.g. `examples/visual_gen/cat_piano.png` is loaded by
`tests/unittest/_torch/visual_gen/`), and location alone cannot
distinguish a fixture from a doc diagram. Image edits therefore fall
back to baseline unless a more specific rule (AD / VG / spec-dec)
claims them inside its source subtree.

`OUT_OF_SCOPE_EXACT_PATHS`, `OUT_OF_SCOPE_FILENAMES`, `OUT_OF_SCOPE_PREFIXES`,
and `OUT_OF_SCOPE_DIRECTORY_FILENAMES` in `out_of_scope.py` list the policies.

## Helpers (`_helpers.py`)

| Helper | Used by | Purpose |
|---|---|---|
| `iter_diff_changes(diff)` | waives, testlist | Yields `(sign, body)` for each `+`/`-` content line. |
| `iter_diff_post_line_numbers(diff)` | testdef | Yields post-image line numbers for AST scope mapping; `-` lines anchor to the next surviving line. |
| `iter_diff_added_post_line_numbers(diff)` | testdef | Same, but `+` lines only — for callers reading meaning off the post-image. |
| `iter_diff_pre_image(diff)` | testdef | Yields `(sign, body)` reconstructing each hunk's pre-image (`-` + context); `("@", "")` marks a hunk boundary. |
| `lookup_ids_into_block_filters` | waives, testlist | Resolves test IDs to block filters and misses. Waives use per-context matching. |
| `lookup_paths_into_block_filters` | testdef | Runs `find_match_for_path` over a set of anchors; returns block_filters and miss set. |
| `resolve_affected_stages` | all narrowing rules | Maps `block_filters` keys to stage names via `stages_by_yaml_stem`. |
| `stages_by_yaml_stem` | all rules | Builds `{yaml_stem: [Stage, ...]}` index from the stages parsed from `test_stage_configs.json`. |


ModelingV2 test-side cross-directory associations are declared in the
`MODELING_V2_TEST_GROUPS` table in `tests_def.py`. They preserve the existing
component selection scope while related tests occupy both category and
ops/category directories.
Whole-file associations add to the ordinary walk-up anchors. Function/class
changes preserve associations for directory registrations while retaining
precise file/function selection in other blocks. The shared FP4 MoE helper
explicitly selects the ModelingV2 unit root, including its model-family
consumers and CPU guard.
The tables are checked against real repository paths and test-db registration.
