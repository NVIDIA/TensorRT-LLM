<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# AGENTS.md — test lists

Scope: this directory and its descendants, including `waives.txt` and `test-db/`.
Supplements the repository-root and `tests/AGENTS.md` guidance.

## Waive list

- **Keep registrations for tests you intend to fix.** Add one
  `<test> SKIP (reason)` line to `waives.txt` with a tracking bug (no `#`
  fragment — `#` starts a comment anywhere on the line) or brief explanation.
  For outer test-db entries, copy the exact selector and options (order, spaces,
  quotes) and omit `ISOLATION`, `TIMEOUT (N)`, and YAML comments.
- **Choose the right scope.** Unprefixed skips all platforms; `full:<platform>/`
  targets a stage prefix before its first `-` (case-sensitive, e.g.,
  `full:DGX_H100/`, `full:A100X/`, `full:CPU/`, not `H100` or `A100`);
  `full:sm<N>/` checks device 0's detected SM. Use case/function or
  platform-specific waives for isolated failures; temporary broader waives are
  fine for widespread breakages if you note what unaffected coverage they
  disable and narrow/remove them once fixed. Verify the skip reason in the run.
- **Sorting and duplicates.** Keep `waives.txt` sorted by whole line
  (`file-contents-sorter` reorders it in pre-commit; re-stage if modified).
  `waive list check` rejects duplicate selectors even when `SKIP` reasons differ.
- **Retiring tests.** When dropping a low-value or redundant test, remove its
  YAML registrations and obsolete waives and explain the decision in the PR
  instead of waiving it indefinitely.

For PR/TOT waive merging, outer vs. inner `unittest/` matching, platform/SM
edge cases, and implementation pointers, read the
[waive list reference](README.md#waive-list-reference).

## Test registration and batching

Applies to CPU and GPU `unittest/` bridge entries; ordinary integration tests
and native C++ wrappers keep their own case selectors and launch requirements.

- **Avoid duplicate execution.** Reuse an existing file or parent-directory
  entry when its markers and options already select the case. Each `unittest`
  entry launches a separate inner pytest run; group compatible cases from the
  same file into one entry per stage to share process-local setup.
- **Preserve execution boundaries.** Keep intentional partial selectors,
  multi-rank launchers, and required `ISOLATION` boundaries. `ISOLATION`
  separates only the outer test-list entry; it does not isolate inner unit tests
  or disable inner pytest workers.
- **When consolidating, renaming, or re-batching entries** (not needed for
  routine single-entry additions): verify real pytest collection (node IDs,
  multiplicity, skip/xfail), check worker lookup in `agg_unit_mem_df.csv`
  (unmatched entries default to serial), update affected waivers and CBTS rules,
  and validate execution compatibility (including GPU memory and retained CUDA
  or process-group state on GPU stages). See the
  [batching and re-grouping reference](README.md#batching-and-re-grouping-reference)
  for the full validation checklist.

## Stage placement and multi-GPU splits

Applies when adding or moving `test-db/*.yml` entries across GPU counts,
orchestrators, or `pre_merge` / `post_merge` stages.

- **Future-proof multi-GPU splits.** Prefer one registered positive GPU-count
  marker per hardware tier (such as `-m "gpu2"` and `-m "gpu4"`). When markers
  cannot express the intended split, use explicit allowlists or node IDs rather
  than negated `-k "not (...)"` expressions (which can interact poorly with
  CBTS selector matching, and never put a negated complement on a smaller GPU
  stage where newly added larger-world tests would silently `pytest.skip`).
  Verify both CBTS-filtered test-db output and pytest collection on each stage.
- **Prevent unintended duplicate runs across orchestrators.** Omitted
  `orchestrator` terms match both MPI and Ray stages. Set an explicit
  `orchestrator` term (`mpi` or `ray`) on any `test-db` block that would
  otherwise match both stages when the tests are intended for only one.
- **Preserve coverage and shard balance when moving entries.** When demoting to
  `post_merge`, verify that an active `post_merge` stage actually selects the
  moved entries (GPU type, GPU count, and all condition terms match), preserve
  existing `TIMEOUT` suffixes, and update affected `waives.txt` entries if
  selectors change. After moving tests across stages, check the slowest shard
  in each affected pre-merge or post-merge stage and adjust shard counts in
  `jenkins/L0_Test.groovy` as needed.
