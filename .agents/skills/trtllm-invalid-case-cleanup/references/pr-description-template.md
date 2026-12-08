# PR Description Template

Title: `[None][test] Invalid L0 and QA test clean up`

Replace `None` with a JIRA or NVBug id when one exists. Open a draft PR with this command. `GITHUB_USERNAME` is `gh api user --jq .login`. `BRANCH` is `${GITHUB_USERNAME}/invalid-case-cleanup`, already pushed to the fork remote. `gh pr create` prints the PR URL; report that URL back. Fill every section of the body; write `none` rather than deleting a section.

```bash
gh pr create \
  --draft \
  --repo NVIDIA/TensorRT-LLM \
  --base main \
  --head "${GITHUB_USERNAME}:${BRANCH}" \
  --title "[None][test] Invalid L0 and QA test clean up" \
  --body-file /path/to/pr-body.md
```

```markdown
## Summary

<Two or three sentences summarizing the audited scope (full L0/QA scan or specific list/subsystem), how many invalid entries/tests were cleaned up under Condition 1 (entirely skipped) and Condition 2 (claim mismatch / undocumented escape or fallback / test entry duplicate), and the two commits inspected. First commit: Untracked skip, Tracked skip without waive, Dead block, and Duplicate entry. Second commit: Other. Write `none` for an empty commit.>

## How the cases were found

- **Scope:** <Lists and subsystems actually inspected (for example `tests/integration/test_lists/test-db/l0_*.yml`, `tests/integration/test_lists/qa/**`, or a specific list/subsystem), resolved against `jenkins/L0_Test.groovy` (for L0), QA launch/consumer configs (for QA), `tests/integration/test_lists/waives.txt`, test code, and product source.>
- **Condition 1 (C1, Entirely skipped):** Verified whether at least 1 subtest per entry executes by the specific entry on the corresponding platform (`--unittest-markexpr`, `--run-ray`, markers, fixtures, waives, CTest/GTest wrappers, perf sanity). Each static C1 candidate is kept for manual review, with its [test history](https://trtllm-infra-dashboard.nvidia.com/test-history) link and the date the skip started. Items skipped due to `tests/integration/test_lists/waives.txt` are ignored.
- **Condition 2 (Claim mismatch, escape path, silent fallback, or 100% duplicate):** Traced claims (node id, params, docstrings, comments) through test bodies and source selectors/validators to confirm the claimed path runs without silent bypass or fallback, and that the entry is not the same leaf as a sibling test or a narrower entry already selected by a file or directory entry on the same stage and markexpr.
- **Ownership:** A deleted or edited list entry names the list-line author. A test edit names the test-function author. Both actions name both authors. No raw email addresses. Use the CODEOWNERS team (last match wins across test and source paths) only when a line author is missing or inactive.

## Decisions

| # | Entry or test | Criterion | Type | Owner | Why it is invalid (evidence) | Change | Coverage afterwards |
|---|---|---|---|---|---|---|---|
| 1 | `<node id or list entry>` | C1 / C2 | `<Type from the skill report>` | `<list entry or test>: <name> (<sha>)`; or `@NVIDIA/trt-llm-...` when that author is missing or inactive | `<what the test claims or schedule expects> vs <what happens>`, `path/to/file.py:<line>`. History: `<link or unavailable>`. Skipped since: `<date or no tracked start>` | removed from `l0_x.yml` / moved to `l0_y.yml` / fixed / unlisted with NOTE / skip changed to fail / left for manual review | still runs on `<stage>` via `<test>`; or **lost** |

## Unchanged on purpose / Unresolved

- `<entry>`: <why it passed C1/C2 (for example documented fallback test), or why it stays unresolved without target hardware>.

## Test placement

<One sentence per moved or retained entry explaining which live stage runs it now and why frequency/cost match `tests/AGENTS.md`, or `none`.>

## Validation

- [ ] `python3 scripts/check_test_list.py --validate --check-duplicate-waives`
- [ ] `python3 scripts/check_test_list.py --l0 --waive`
- [ ] `pytest --collect-only -q` on every touched test file (unlisted ids still collect)
- [ ] `pre-commit run --files <changed files>`
- Not run locally: <check and reason, or "none">

## Restoring an unlisted test

For each test kept in the tree with a `# NOTE:`: the change required before restoring it to an L0 list (or `none`).
```

Writing rules:

- Open with the `gh pr create` command above: `--draft`, `--repo NVIDIA/TensorRT-LLM`, `--base main`, `--head <github-username>:<branch>`, and the filled template passed via `--body-file <path>`.
- One row per decision (shared root causes may share an evidence cell); cite exact `file:line`.
- Name the list-line author when the action deletes or edits the list entry, and the test-function author when the action changes the test, each with a short SHA (no raw email addresses). Use the CODEOWNERS team only when git history is absent or that author is missing or inactive.
- State remaining coverage explicitly (`<stage>` + `<test>`, or **lost**); a smaller list alone does not prove equal coverage.
- Keep one PR and two commits. The first commit contains **Untracked skip**, **Tracked skip without waive**, **Dead block**, and **Duplicate entry**. The second commit contains **Other**. Name both commits in the summary, or write `none` when a group is empty.
