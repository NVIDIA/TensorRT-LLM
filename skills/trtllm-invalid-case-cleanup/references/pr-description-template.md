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
  --body "$(cat <<EOF
<this template, every section filled>
EOF
)"
```

```markdown
## Summary

<Two or three sentences summarizing the full-repo L0 `test-db` validity audit (`l0_*.yml`), how many invalid entries/tests were cleaned up under Condition 1 (entirely skipped) and Condition 2 (claim mismatch / undocumented escape or fallback / 100% duplicate), and the commit/HEAD inspected.>

## How the cases were found

- **Scope:** Full scan of all `tests/integration/test_lists/test-db/l0_*.yml` entries resolved against `jenkins/L0_Test.groovy`, `tests/integration/test_lists/waives.txt`, test code, and product source.
- **Condition 1 (Not entirely skipped):** Verified whether at least 1 subtest per entry executes on at least 1 matching live stage (`--unittest-markexpr`, `--run-ray`, markers, fixtures, waives, CTest/GTest wrappers, perf sanity). Each static C1 candidate is kept for manual review, with its [test history](https://trtllm-infra-dashboard.nvidia.com/test-history) link and the date the skip started.
- **Condition 2 (Exact claim, no undocumented escape/fallback, no 100% duplicate):** Traced claims (node id, params, docstrings, comments) through test bodies and source selectors/validators to confirm the claimed path runs without silent bypass or fallback, and that the entry is not the same leaf as a sibling test or a narrower entry already selected by a file or directory entry on the same stage and markexpr.
- **Ownership:** CODEOWNERS team (last match wins across test and source paths). A deleted list entry adds the list-line author. A test edit adds the test-function author. Both actions add both authors. No raw email addresses.

## Decisions

| # | Entry or test | Criterion | Type | Owner | Why it is invalid (evidence) | Change | Coverage afterwards |
|---|---|---|---|---|---|---|---|
| 1 | `<node id or list entry>` | C1 / C2 | `<Type from the skill report>` | `@NVIDIA/trt-llm-...`; `<list entry or test>: <name> (<sha>)` | `<what the test claims or schedule expects> vs <what happens>`, `path/to/file.py:<line>`. History: `<link or unavailable>`. Skipped since: `<date or no tracked start>` | removed from `l0_x.yml` / moved to `l0_y.yml` / fixed / unlisted with NOTE / skip changed to fail / left for manual review | still runs on `<stage>` via `<test>`; or **lost** |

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

- Open with the `gh pr create` command above: `--draft`, `--repo NVIDIA/TensorRT-LLM`, `--base main`, `--head <github-username>:<branch>`, and the filled template as `--body "$(cat <<EOF` … `EOF)"`.
- One row per decision (shared root causes may share an evidence cell); cite exact `file:line`.
- Always include the CODEOWNERS team. Add the list-line author when the action deletes or edits the list entry, and the test-function author when the action changes the test, each with a short SHA (no raw email addresses). When git history is absent, write `author unavailable`.
- State remaining coverage explicitly (`<stage>` + `<test>`, or **lost**); a smaller list alone does not prove equal coverage.
