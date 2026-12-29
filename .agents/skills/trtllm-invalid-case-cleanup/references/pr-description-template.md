<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# PR Description Template

Title: `[None][test] Invalid L0 and QA test clean up`

Replace `None` with a JIRA or NVBug id when one exists. Follow [step 8](../SKILL.md#8-commit-push-or-open-a-pr-when-requested) to resolve the fork login (`GITHUB_USERNAME`), check for open cleanup PRs, and push the audit branch (`BRANCH`). Use both values in the draft PR command below. Report the URL printed by `gh pr create`. Fill every section of the body and write `none` for empty sections.

```bash
GH_CONFIG_DIR="${GH_CONFIG_DIR:-$HOME/.config/gh}" gh pr create \
  --draft \
  --repo NVIDIA/TensorRT-LLM \
  --base main \
  --head "${GITHUB_USERNAME}:${BRANCH}" \
  --title "[None][test] Invalid L0 and QA test clean up" \
  --body-file /path/to/pr-body.md
```

```markdown
## Summary

<Two or three sentences summarizing the audited scope (full L0/QA scan or specific list/subsystem), how many invalid entries/tests were cleaned up under Condition 1 (entirely skipped) and Condition 2 (claim mismatch / undocumented escape or fallback / test entry duplicate), and the two commits inspected. Summarize the removals of untracked skips, retired dead blocks, and duplicate entries in the first commit and the remaining edits in the second. Exclude edits for entries marked **Unresolved** or **Cleanup Deferred** from both commits. Write `none` for an empty commit.>

## How the cases were found

- **Scope:** <Lists and subsystems actually inspected (for example `tests/integration/test_lists/test-db/l0_*.yml`, `tests/integration/test_lists/qa/**`, or a specific list/subsystem), resolved against `jenkins/L0_Test.groovy` (for L0), QA launch/consumer configs (for QA), `tests/integration/test_lists/waives.txt`, test code, and product source.>
- **Condition 1 (C1, Entirely skipped):** Verified whether at least 1 subtest per entry executes by the specific entry on the corresponding platform (`--unittest-markexpr`, `--run-ray`, markers, fixtures, waives, CTest/GTest wrappers, perf sanity). Record history and the skip start date. Keep candidates with a credible passing result on their own scheduled lane registered and mark **Unresolved**, with the static evidence and run link. Count fully waived entries separately.
- **Condition 2 (Claim mismatch, escape path, silent fallback, or 100% duplicate):** Traced claims (node id, params, docstrings, comments) through test bodies and source selectors/validators to confirm the claimed path runs without silent bypass or fallback, and that the entry is not the same leaf as a sibling test or a narrower entry already selected by a file or directory entry on the same stage and markexpr with compatible execution boundaries, ISOLATION, and TIMEOUT.
- **Ownership:** A deleted or edited list entry names the list-line author. A test edit names the test-function author. Both actions name both authors. No raw email addresses. Use the CODEOWNERS team (last match wins across test and source paths) only when a line author is missing or inactive.

## Decisions

| # | Entry or test | Criterion | Type | Owner | Why it is invalid (evidence) | Change | Coverage afterwards |
|---|---|---|---|---|---|---|---|
| 1 | `<node id or list entry>` | C1 / C2 | `<Type from the skill report>` | `<list entry or test>: <name> (<sha>)`; or `@NVIDIA/trt-llm-...` when that author is missing or inactive | `<what the test claims or schedule expects> vs <what happens>`, `path/to/file.py:<line>`. History: `<link or unavailable>`. Skipped since: `<date or no tracked start>` | removed from `l0_x.yml` / fixed / unlisted / obsolete waive removed | still runs on `<stage>` via `<test>`; or **lost** |

## Manual Review

Use the step 6 report format. Include one row per distinct entry and name every repeating block. Write `none` under an empty heading.

### Unresolved

| Entry and list locations | Stages or QA lanes | Criterion and evidence | Reason for review | Owner | Next step |
|---|---|---|---|---|---|
| <selector and list locations> | <affected lanes and settings> | <suspected criterion, exact file:line, and run links if applicable> | <missing or conflicting evidence> | <CODEOWNERS team> | <evidence needed to decide validity> |

### Cleanup Deferred

| Entry and list locations | Stages or QA lanes | Criterion and evidence | Reason for review | Owner | Next step |
|---|---|---|---|---|---|
| <selector and list locations> | <affected lanes and settings> | <confirmed criterion and type, exact file:line, and run links if applicable> | <safeguard blocking cleanup> | <CODEOWNERS team> | <action needed to proceed> |

## Unchanged on purpose

- `<entry>`: <why it passed C1 and C2, or why it remains Waived>.

## Test placement

<For each retained entry, name the live stage or QA lane that already runs it and explain why frequency/cost match `tests/AGENTS.md`, or write `none`. Put proposed moves and fixes that enable execution in Cleanup Deferred, naming the destination and the explicit stage or QA run needed for the owner to proceed under step 7.>

## Validation

- [ ] `python3 scripts/check_test_list.py --validate --check-duplicate-waives`
- [ ] `pytest --collect-only -q` on every touched test file (unlisted ids still collect)
- [ ] `pre-commit run --files <changed files>`
- [ ] Targeted CPU list-contract tests with a matching build, when applicable
- [ ] Rendered entry counts checked against affected live L0 split counts, including the exact count for multi-node PerfSanity
- [ ] Edited QA lists validated with their consumer and live group contents checked, when applicable
- For removals: request explicit CPU L0 coverage (for example, `/bot run --disable-cbts --stage-list "CPU-Generic-*"` after the normal run).
- Report each result against the assembled publication tree. Record missing checks below.
- Not run locally: <check and reason, or "none">

## Restoring an unlisted test

For each unlisted test kept in the tree: the change required before restoring it to an L0 list (or `none`).
```

Writing rules:

- Open with the `gh pr create` command above: `--draft`, `--repo NVIDIA/TensorRT-LLM`, `--base main`, `--head <github-username>:<branch>`, and the filled template passed via `--body-file <path>`.
- One row per decision (shared root causes may share an evidence cell); cite exact `file:line`.
- List every removed registration and each obsolete waive deleted in the Decisions table. Keep each waive deletion in the commit with the removal or parameter change that caused it.
- Name the list-line author when the action deletes or edits the list entry, and the test-function author when the action changes the test, each with a short SHA (no raw email addresses). Use the CODEOWNERS team only when git history is absent or that author is missing or inactive.
- State remaining coverage explicitly (`<stage>` + `<test>`, or **lost**); a smaller list alone does not prove equal coverage.
- Use one PR per audit with up to two cleanup commits. Put removals of **Untracked skip**, retired **Dead block**, and **Duplicate entry** cases in the first commit and the remaining edits in the second. Exclude edits for entries marked **Unresolved** or **Cleanup Deferred** from both commits. Name the commits in the summary and write `none` for an empty group.
